#define CONTEXT_GROUPS 4
// EXL3 mul1, Muse projection on Apple silicon. One block of 128 entries per SIMD group.
#include <metal_stdlib>
using namespace metal;

inline float4 butterfly(float4 x, uint lane) {
    float4 y = float4(x.x+x.y, x.x-x.y, x.z+x.w, x.z-x.w);
    y = float4(y.xy+y.zw,y.xy-y.zw);
    #pragma unroll
    for(ushort j=1;j<=16;j*=2) {
        float4 alt=simd_shuffle_xor(y,j);
        y=(lane & j) ? alt-y : y+alt;
    }
    return y*0.08838834764831845f;
}

// The M5 tensor path consumes two pairs from opposite 8-column halves.
// The fused rotation writes the four numbers together once, in their final half
// precision. No warp permutes a sample again inside a weight loop.
inline void pack_input(device half2* dst, uint i, float4 v) {
    uint p=(i & ~3u)*2+((i&1u)<<2)+((i>>1)&1u);
    dst[p] = half2(v.xy);
    dst[p+2] = half2(v.zw);
}

// Muse cached decode. Compiled with the same butterfly and half-pair packing
// as the independent single-matrix kernels. One SIMD lane carries 4 channels.
#include <metal_stdlib>
using namespace metal;
constant uint HW = 6656/4;
constant uint QW = 4096/4;
constant uint KW = 256/4;

inline float magnitude(device const float4* x, uint lane, uint g, uint tid,
                       threadgroup float *buf) {
    float s=0;
    for(uint j=tid;j<HW;j+=256) s+=dot(x[j],x[j]);
    s=simd_sum(s);
    if(lane==0)buf[g]=s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rsqrt(simd_sum(lane<8 ? buf[lane] : 0.f)/6656.f+1e-5f);
}

kernel void enter(device const float4 *x [[buffer(0)]],device const float4 *norm [[buffer(1)]],
                  device const half4 *qu [[buffer(2)]],device const half4 *ku [[buffer(3)]],
                  device const half4 *vu [[buffer(4)]],device const half4 *gu [[buffer(5)]],
                  device half2 *q [[buffer(6)]],device half2 *k [[buffer(7)]],
                  device half2 *v [[buffer(8)]],device half2 *gate [[buffer(9)]],
                  uint t [[threadgroup_position_in_grid]],uint id [[thread_index_in_threadgroup]],
                  ushort g [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[8];
    float a=magnitude(x+t*HW,lane,g,id,buf);
    for(uint j=id;j<HW;j+=256) {
        uint i=t*HW+j;
        float4 z=x[i]*a*norm[j];
        pack_input(q,i,butterfly(z*float4(qu[j]),lane));
        pack_input(k,i,butterfly(z*float4(ku[j]),lane));
        pack_input(v,i,butterfly(z*float4(vu[j]),lane));
        pack_input(gate,i,butterfly(z*float4(gu[j]),lane));
    }
}
kernel void midway(device const float4 *x [[buffer(0)]],device const float4 *norm [[buffer(1)]],
                   device const half4 *gu [[buffer(2)]],device const half4 *uu [[buffer(3)]],
                   device half2 *gate [[buffer(4)]],device half2 *up [[buffer(5)]],
                   uint t [[threadgroup_position_in_grid]],uint id [[thread_index_in_threadgroup]],
                   ushort g [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[8];
    float a=magnitude(x+t*HW,lane,g,id,buf);
    for(uint j=id;j<HW;j+=256) {
        uint i=t*HW+j;
        float4 z=x[i]*a*norm[j];
        pack_input(gate,i,butterfly(z*float4(gu[j]),lane));
        pack_input(up,i,butterfly(z*float4(uu[j]),lane));
    }
}
kernel void readout(device const float4 *x [[buffer(0)]],device const float4 *norm [[buffer(1)]],
                   device const half4 *su [[buffer(2)]],device half2 *input [[buffer(3)]],
                   uint t [[threadgroup_position_in_grid]],uint id [[thread_index_in_threadgroup]],
                   ushort g [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[8];
    float a=magnitude(x+t*HW,lane,g,id,buf);
    for(uint j=id;j<HW;j+=256) {
        uint i=t*HW+j;
        pack_input(input,i,butterfly(x[i]*a*norm[j]*float4(su[j]),lane));
    }
}
kernel void residual(device float4 *x [[buffer(0)]],device const float4 *norm [[buffer(1)]],
                     device const half4 *sv [[buffer(2)]],device const float4 *raw [[buffer(3)]],
                     uint t [[threadgroup_position_in_grid]],uint id [[thread_index_in_threadgroup]],
                     ushort g [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[8];
    float4 val[7];
    float acc=0.f;
    #pragma unroll
    for(uint i=0;i<7;i++){
        uint j=id+i*256;
        float4 z=0;
        if(j<HW)z=butterfly(raw[t*HW+j],lane)*float4(sv[j]);
        val[i]=z;
        acc+=dot(z,z);
    }
    acc=simd_sum(acc);
    if(!lane)buf[g]=acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a=rsqrt(simd_sum(lane<8 ? buf[lane] : 0.f)/6656.f+1e-8f);
    #pragma unroll
    for(uint i=0;i<7;i++){
        uint j=id+i*256;
        if(j<HW)x[t*HW+j]+=val[i]*a*norm[j];
    }
}

// Original HF tensors use pairs separated by 64. Keep that order through
// the dot product. One shuffle in each 32-lane group finds the other half.
kernel void append_kv(device const float4 *q [[buffer(0)]],device const float4 *k [[buffer(1)]],
                      device const float4 *v [[buffer(2)]],device const half4 *qv [[buffer(3)]],
                      device const half4 *kv [[buffer(4)]],device const half4 *vv [[buffer(5)]],
                      device float4 *query [[buffer(6)]],device float4 *keys [[buffer(7)]],
                      device float4 *vals [[buffer(8)]],device const float4 *rot [[buffer(9)]],
                      constant uint2 &cfg [[buffer(10)]],
                      uint idx [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    uint row=idx/34;
    uint head=idx%34;
    uint pos=cfg.x+row;
    bool qhead=head<32;
    uint j=(head%32)*32+lane;
    uint i=row*(qhead?QW:KW)+j;
    float4 z=qhead ? butterfly(q[i],lane)*float4(qv[j]) : butterfly(k[i],lane)*float4(kv[j]);
    z*=rsqrt(simd_sum(dot(z,z))*(1.f/128.f)+1e-5f)*(qhead?3.87f:1.f);
    if(cfg.y){
        float4 c=rot[pos*32+(lane&15)];
        float4 s=rot[pos*32+16+(lane&15)];
        float4 other=simd_shuffle_xor(z,ushort(16));
        z=z*c+(lane>=16 ? other : -other)*s;
    }
    if(qhead)query[i]=z;
    else{
        keys[pos*KW+j]=z;
        vals[pos*KW+j]=butterfly(v[i],lane)*float4(vv[j]);
    }
}

// Split each head's causal interval across S groups. The online maximum
// keeps all exponentials <= 1. Merge disjoint normalizers before gating.
kernel void attend_cached(device const float4 *q [[buffer(0)]],device const float4 *keys [[buffer(1)]],
                          device const float4 *vals [[buffer(2)]],device const float4 *gate [[buffer(3)]],
                          device const half4 *gv [[buffer(4)]],device const half4 *ou [[buffer(5)]],
                          device half2 *out [[buffer(6)]],constant uint2 &cfg [[buffer(7)]],
                          uint idx [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
                          ushort group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint S=CONTEXT_GROUPS;
    threadgroup float4 partial[S*32];
    threadgroup float2 stats[S];
    uint head=idx%32, row=idx/32;
    uint j=head*32+lane;
    uint k=(head/16)*32+lane;
    uint i=row*QW+j;
    uint end=cfg.x+row+1;
    uint start=(cfg.y && end>2048)?(end-2048):0;
    float4 x=q[i];
    float m=-1e30f;
    float sum=0.f;
    float4 h=0.f;
    for(uint p=start+group;p<end;p+=S){
        float score=simd_sum(dot(x,keys[p*KW+k]))*0.08838834764831845f;
        float a=exp(-abs(score-m));
        float4 v=vals[p*KW+k];
        bool bigger=score>m;
        h=bigger ? h*a+v : h+v*a;
        sum=bigger ? sum*a+1.f : sum+a;
        m=max(score,m);
    }
    partial[group*32+lane]=h;
    if(!lane)stats[group]=float2(m,sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!group){
        m=stats[0].x;
        #pragma unroll
        for(uint g=1;g<S;g++)m=max(m,stats[g].x);
        sum=0.f;
        h=0.f;
        #pragma unroll
        for(uint g=0;g<S;g++){
            float w=exp(stats[g].x-m);
            h+=partial[g*32+lane]*w;
            sum+=stats[g].y*w;
        }
        float4 gg=butterfly(gate[i],lane)*float4(gv[j]);
        float4 v=(h/sum)/(1.f+exp(-gg));
        pack_input(out,i,butterfly(v*float4(ou[j]),lane));
    }
}

// Recover and soft-cap all real vocabulary logits. Last 64 rows are padding.
kernel void classify(device const float4 *raw [[buffer(0)]],device const half4 *sv [[buffer(1)]],
                     device float4 *logits [[buffer(2)]],uint i [[thread_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    uint j=i%(202112/4);
    float4 z=butterfly(raw[i],lane)*float4(sv[j]);
    if(j<202048/4)logits[(i/(202112/4))*(202048/4)+j]=20.f*tanh(z*(0.1961161345243454f/20.f));
}
