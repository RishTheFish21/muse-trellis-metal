// A persistent Muse decoder or contiguous decoder segment for the M5.
// A synchronous call enqueues all layers in one command buffer. No host copy
// or wait between attention, the three compressed FFN matrices and residuals.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <vector>

namespace {
using Buf=id<MTLBuffer>;
using Kernel=id<MTLComputePipelineState>;
using Device=id<MTLDevice>;
using Encoder=id<MTLComputeCommandEncoder>;
using Clock=std::chrono::steady_clock;
constexpr size_t H=6656,F=19968,Q=4096,KV=256,PAD=202112,V=202048;
constexpr auto SHARED=MTLResourceStorageModeShared;

struct Ops {
    Kernel attention[5];
    NSArray *ffn;
};
struct Node {
    Buf w[33]; // 5 attention triples, 3 FFN triples + LUT + 2 maps, 4 norms, K and V
    int index;
    int mode;
    Ops block;
    Ops single;
};
struct Decoder {
    Device dev;
    id<MTLCommandQueue> queue;
    Buf b[22];
    NSArray *common;
    NSMutableDictionary *compiled;
    std::vector<std::unique_ptr<Node>> nodes;
    int width, split, groups, limit;
    int length=0;
    Kernel head,head_one;
    Buf lm[6];
    size_t bytes=0;
};

NSArray* programs(Decoder* d,const char* src,NSArray* names,bool single=false) {
    if(!src)return nil;
    NSString* code=[NSString stringWithUTF8String:src];
    if(!code)return nil;
    if(single && d->width!=1) {
        NSString *key=[NSString stringWithFormat:@"#define BATCH %d\n",d->width];
        if([code componentsSeparatedByString:key].count!=2)return nil;
        code=[code stringByReplacingOccurrencesOfString:key withString:@"#define BATCH 1\n"];
    }
    NSArray* cached=d->compiled[code];
    if(cached)return cached;
    NSError* err=nil;
    auto library=[d->dev newLibraryWithSource:code options:[MTLCompileOptions new] error:&err];
    if(!library){std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);return nil;}
    NSMutableArray* result=[NSMutableArray array];
    for(NSString* key in names){
        auto fn=[library newFunctionWithName:key];
        if(!fn)return nil;
        auto k=[d->dev newComputePipelineStateWithFunction:fn error:&err];
        if(!k){std::fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);return nil;}
        NSUInteger threads=32;
        if([key isEqualToString:@"enter"]||[key isEqualToString:@"residual"]||
           [key isEqualToString:@"readout"]||[key isEqualToString:@"midway"])threads=256;
        else if([key isEqualToString:@"attend_cached"])threads=32*d->groups;
        else if([key hasPrefix:@"mat_"]||[key isEqualToString:@"core"])threads=32*d->split;
        if(k.threadExecutionWidth!=32||k.maxTotalThreadsPerThreadgroup<threads)return nil;
        [result addObject:k];
    }
    d->compiled[code]=result;
    return result;
}

Buf alloc(Decoder* d,size_t len,const void* p=nullptr) {
    if(!len||len>size_t(512<<20))return nil;
    auto b=p?[d->dev newBufferWithBytes:p length:len options:SHARED]:
             [d->dev newBufferWithLength:len options:SHARED];
    if(!b)return nil;
    d->bytes+=len;
    return b;
}

inline void sync(Encoder e) {[e memoryBarrierWithScope:MTLBarrierScopeBuffers];}
inline void launch(Encoder e,Kernel p,NSUInteger count,NSUInteger threads,
                   std::initializer_list<Buf> list,const uint32_t* control=nullptr) {
    [e setComputePipelineState:p];
    NSUInteger i=0;
    for(auto item:list)[e setBuffer:item offset:0 atIndex:i++];
    if(control)[e setBytes:control length:8 atIndex:i];
    [e dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
}

void encode(Decoder* d,Node* node,Encoder e,NSUInteger rows,int position) {
    const auto& s=d->common;
    const auto& ops=rows==1?node->single:node->block;
    const auto& a=ops.attention;
    auto &b=d->b;
    auto &w=node->w;
    NSUInteger lanes=32*d->split;
    uint32_t cfg[]={uint32_t(position),uint32_t((node->index+1)%4!=0)};
    launch(e,s[0],rows,256,{b[0],w[27],w[1],w[4],w[7],w[13],b[1],b[2],b[3],b[4]});
    sync(e);
    launch(e,a[0],Q/16,lanes,{w[0],b[1],b[5],b[20]});
    launch(e,a[1],KV/16,lanes,{w[3],b[2],b[6],b[20]});
    launch(e,a[2],KV/16,lanes,{w[6],b[3],b[7],b[20]});
    launch(e,a[4],Q/16,lanes,{w[12],b[4],b[8],b[20]});
    sync(e);
    launch(e,s[1],rows*34,32,{b[5],b[6],b[7],w[2],w[5],w[8],b[9],w[31],w[32],b[21]},cfg);
    sync(e);
    launch(e,s[2],rows*32,32*d->groups,{b[9],w[31],w[32],b[8],w[14],w[10],b[10]},cfg);
    sync(e);
    launch(e,a[3],H/16,lanes,{w[9],b[10],b[11],b[20]});
    sync(e);
    launch(e,s[3],rows,256,{b[0],w[28],w[11],b[11]});
    sync(e);
    launch(e,s[4],rows,256,{b[0],w[29],w[16],w[19],b[12],b[13]});
    sync(e);
    auto f=ops.ffn;
    auto lut=node->mode==1?b[20]:w[24];
    launch(e,f[0],F/16,lanes,{w[15],b[12],b[14],lut});
    launch(e,f[1],F/16,lanes,{w[18],b[13],b[15],lut});
    sync(e);
    if(node->mode==1){
        launch(e,f[2],rows*F/128,32,{b[14],b[15],w[17],w[20],w[22],b[18]});
    }else{
        launch(e,f[2],rows*F/128,32,{b[14],b[15],w[17],w[20],w[25],w[26],b[16],b[17]});
        sync(e);
        launch(e,f[3],rows*F/128,32,{b[16],b[17],w[22],b[18]});
    }
    sync(e);
    launch(e,f.lastObject,H/16,lanes,{w[21],b[18],b[19],lut});
    sync(e);
    launch(e,s[3],rows,256,{b[0],w[30],w[23],b[19]});
    sync(e);
}

int dispatch(Decoder *d,int rows,int position,bool head,double* gpu) {
    @autoreleasepool {
        auto cmd=[d->queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        if(!cmd||!e)return 8;
        for(auto &p:d->nodes)encode(d,p.get(),e,rows,position);
        if(head){
            auto &b=d->b;
            auto &w=d->lm;
            launch(e,d->common[5],rows,256,{b[0],w[3],w[1],b[1]});
            sync(e);
            launch(e,rows==1?d->head_one:d->head,PAD/16,d->split*32,{w[0],b[1],w[4],b[20]});
            sync(e);
            launch(e,d->common[6],size_t(rows)*PAD/128,32,{w[4],w[2],w[5]});
        }
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted){
            std::fprintf(stderr,"%s\n",cmd.error.localizedDescription.UTF8String);return 9;
        }
        *gpu=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
        return 0;
    }
}
}

extern "C" void* muse_new(const char* src,int width,int limit,int split,int groups,
                           const void* rotation,const void* lookup) {
    if(width<1||width>16||limit<width||limit>8192||!rotation||!lookup||
       !(split==1||split==2||split==4||split==8)||
       !(groups==1||groups==2||groups==4||groups==8))return nullptr;
    @autoreleasepool {
        auto ptr=std::make_unique<Decoder>();
        Decoder* d=ptr.get();
        d->dev=MTLCreateSystemDefaultDevice();
        d->queue=[d->dev newCommandQueue];
        d->compiled=[NSMutableDictionary dictionary];
        d->width=width;d->limit=limit;d->groups=groups;d->split=split;
        d->common=programs(d,src,@[@"enter",@"append_kv",@"attend_cached",@"residual",
                                 @"midway",@"readout",@"classify"]);
        if(!d->dev||!d->queue||!d->common)return nullptr;
        const size_t size[]={H*4,H*2,H*2,H*2,H*2,Q*4,KV*4,KV*4,Q*4,Q*4,Q*2,H*4,
                             H*2,H*2,F*4,F*4,F*4,F*4,F*2,H*4};
        for(int i=0;i<20;i++){
            d->b[i]=alloc(d,width*size[i]);
            if(!d->b[i])return nullptr;
        }
        d->b[20]=alloc(d,131072,lookup);
        d->b[21]=alloc(d,limit*128*4,rotation);
        if(!d->b[20]||!d->b[21])return nullptr;
        return ptr.release();
    }
}

extern "C" int muse_append(void* obj,int index,int mode,const void** data,const uint64_t* sizes,
                            const char** src) {
    if(!obj||index<0||index>=52||!(mode==1||mode==2)||!data||!sizes||!src)return 1;
    @autoreleasepool {
        auto d=static_cast<Decoder*>(obj);
        if(d->length||(!d->nodes.empty() && index!=d->nodes.back()->index+1))return 2;
        auto n=std::make_unique<Node>();
        n->index=index;n->mode=mode;
        constexpr size_t ins[]={H,H,H,Q,H,H,H,F};
        constexpr size_t outs[]={Q,KV,KV,H,Q,F,F,H};
        for(int j=0;j<8;j++){
            int i=3*j;
            size_t count=ins[j]*outs[j];
            if(!data[i]||!data[i+1]||!data[i+2]||sizes[i]<count/8||sizes[i]>count/2||
               sizes[i+1]!=ins[j]*2||sizes[i+2]!=outs[j]*2)return 3;
            if(j<5){
                NSArray* mat=programs(d,src[j],@[@"core"]);
                NSArray* one=programs(d,src[j],@[@"core"],true);
                if(!mat||!one)return 4;
                n->block.attention[j]=mat[0];
                n->single.attention[j]=one[0];
            }
        }
        auto names=mode==1?@[@"mat_gate",@"mat_up",@"gate_lift",@"mat_down"]:
                           @[@"mat_gate",@"mat_up",@"restore",@"gate_lift",@"mat_down"];
        n->block.ffn=programs(d,src[5],names);
        n->single.ffn=programs(d,src[5],names,true);
        if(!n->block.ffn||!n->single.ffn)return 5;
        size_t extras[]={131072,F*2,F*2,H*4,H*4,H*4,H*4};
        for(int i=0;i<31;i++){
            if(i>=24&&i<27&&mode==1)continue;
            if(!data[i]||(i>=24&&sizes[i]!=extras[i-24]))return 6;
            n->w[i]=alloc(d,sizes[i],data[i]);
            if(!n->w[i])return 7;
        }
        n->w[31]=alloc(d,d->limit*KV*4);
        n->w[32]=alloc(d,d->limit*KV*4);
        if(!n->w[31]||!n->w[32])return 7;
        d->nodes.emplace_back(std::move(n));
        return 0;
    }
}
extern "C" int muse_head(void* obj,const void** data,const uint64_t* sizes,const char* src) {
    if(!obj||!data||!sizes||!src)return 1;
    @autoreleasepool {
        auto d=static_cast<Decoder*>(obj);
        if(d->head)return 2;
        NSArray* mat=programs(d,src,@[@"core"]);
        NSArray* one=programs(d,src,@[@"core"],true);
        if(!mat||!one)return 4;
        size_t size[]={H*PAD/4,H*2,PAD*2,H*4};
        for(int i=0;i<4;i++){
            if(!data[i]||sizes[i]!=size[i])return 5;
            d->lm[i]=alloc(d,sizes[i],data[i]);
            if(!d->lm[i])return 6;
        }
        d->lm[4]=alloc(d,d->width*PAD*4);
        d->lm[5]=alloc(d,d->width*V*4);
        if(!d->lm[4]||!d->lm[5])return 7;
        d->head=mat[0];
        d->head_one=one[0];
        return 0;
    }
}

extern "C" int muse_eval(void* obj,const float* input,int rows,int position,int head,
                          int warm,int count,float* output,float* scores,double* times) {
    if(!obj||!input||!output||!times||warm<0||warm>64||count<1||count>128||
       position<0||rows<1||(head&&(!scores||head!=1)))return 1;
    @autoreleasepool {
        auto d=static_cast<Decoder*>(obj);
        if(rows>d->width||position>d->length||position>d->limit-rows||
           (head&&!d->head)||(!head&&d->nodes.empty()))return 2;
        size_t bytes=rows*H*4;
        for(int iter=-warm;iter<count;iter++){
            auto start=Clock::now();
            std::memcpy([d->b[0] contents],input,bytes);
            double gpu=0.;
            int err=dispatch(d,rows,position,bool(head),&gpu);
            if(err)return err;
            std::memcpy(output,[d->b[0] contents],bytes);
            if(head)std::memcpy(scores,[d->lm[5] contents],size_t(rows)*V*4);
            if(iter>=0){
                times[iter]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                times[iter+count]=gpu;
            }
        }
        d->length=position+rows;
        return 0;
    }
}
extern "C" uint64_t muse_bytes(void* obj) {return obj?static_cast<Decoder*>(obj)->bytes:0;}
extern "C" void muse_delete(void* obj) {
    @autoreleasepool {delete static_cast<Decoder*>(obj);}
}
