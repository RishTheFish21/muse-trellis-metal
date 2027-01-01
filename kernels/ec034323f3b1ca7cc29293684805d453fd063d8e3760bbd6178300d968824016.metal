#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define BATCH 16
#define SPLIT 4
#define LAYOUT 0
#define REDUCE 1
#define BLOCKS 1
#define DELIVERY 0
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

kernel void lift_pair(device const float4 *x [[buffer(0)]],
                      device const half4 *gu [[buffer(1)]],device const half4 *uu [[buffer(2)]],
                      device half2 *ag [[buffer(3)]],device half2 *au [[buffer(4)]],
                      uint i [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    float4 r=x[i];
    pack_input(ag,i,butterfly(r*float4(gu[i%(6656/4)]),lane));
    pack_input(au,i,butterfly(r*float4(uu[i%(6656/4)]),lane));
}

kernel void gate_lift(device const float4 *g [[buffer(0)]],device const float4 *u [[buffer(1)]],
                      device const half4 *gv [[buffer(2)]],device const half4 *uv [[buffer(3)]],
                      device const half4 *du [[buffer(4)]],device half2 *z [[buffer(5)]],
                      uint i [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    uint j=i%(19968/4);
    float4 gg=butterfly(g[i],lane)*float4(gv[j]);
    float4 uu=butterfly(u[i],lane)*float4(uv[j]);
    float4 a=gg/(1.0f+exp(-gg));
    pack_input(z,i,butterfly(a*uu*float4(du[j]),lane));
}

kernel void lower(device const float4 *w [[buffer(0)]], device const half4 *v [[buffer(1)]],
                  device float4 *y [[buffer(2)]],
                  uint i [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    y[i]=butterfly(w[i],lane)*float4(v[i%(6656/4)]);
}

// Compare the LUT with exactly rounded multiplier arithmetic.
// Histogram sum is always in [0,1020], so constructing its half mantissa is exact.
inline half4 expand_mul1(uint4 ids, device const half* lut) {
#if REDUCE==0
    return half4(lut[ids.x],lut[ids.y],lut[ids.z],lut[ids.w]);
#else
    uint4 h=ids * 0x83dcd12du;
#if REDUCE==3
    // Two halfword sums cannot simply add low and high halves because
    // cross-byte carries would cost 255. Keep even and odd columns separate.
    ushort4 even=ushort4(h & 255u)+ushort4((h>>16)&255u);
    ushort4 odd=ushort4((h>>8)&255u)+ushort4(h>>24);
    ushort4 q=even+odd;
#else
    uint4 two=(h&0x00ff00ffu)+((h>>8)&0x00ff00ffu);
#if REDUCE==2
    ushort4 q=ushort4((two*0x00010001u)>>16);
#elif REDUCE==4
    ushort4 q=ushort4((two>>16)+two);
#else
    ushort4 q=ushort4(two)+ushort4(two>>16);
#endif
#endif
    half4 p0=as_type<half4>(q | ushort(0x6400));
    return fma(p0,half4(as_type<half>(ushort(0x1eee))),half4(as_type<half>(ushort(0xc931))));
#endif
}

inline uint word_to_lane(uint n) {
    // inverse of lane -> 4*row + col
    return (n&17u) | ((n&12u)>>1) | ((n&2u)<<2);
}


#define RATE 4
#define K 6656
#define N 19968
kernel void mat_gate(device const ushort *w [[buffer(0)]], device const half4 *x [[buffer(1)]],
                 device float* y [[buffer(2)]], device const half* lut [[buffer(3)]],
                 ushort lane [[thread_index_in_simdgroup]],ushort group [[simdgroup_index_in_threadgroup]],
                 uint tile [[threadgroup_position_in_grid]]) {
    const uint row=((lane>>2)&4)|((lane>>1)&3);
    const uint col=((lane>>2)&2)|(lane&1);
    const uint index=row*4+col;
    const uint first=index*4*RATE;
    const uint pos=first>>4;
    const uint phase=first&15;
    const uint jump=(RATE+1)/2;
    const uint4 sh=uint4(16,16-jump,16-RATE,16-RATE-jump);
    const uint ktiles=K/16;
    const uint words=8*RATE;
    const uint inputIndex0=min(row,uint(BATCH-1))*(K/4)+col;
    const uint inputIndex1=min(row+8,uint(BATCH-1))*(K/4)+col;
#if BATCH == 1
    float4 lo=0,hi=0;
#else
    using Matrix=tensor<device half,dextents<int,2>>;
    matmul2d<matmul2d_descriptor(16,16,32*BLOCKS,false,true,true,
                matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroup> op;
    auto c=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
    #pragma unroll
    for(uint i=0;i<8;i++) c[i]=0.f;
#endif
    for(uint j=group;j<ktiles/(2*BLOCKS);j+=SPLIT) {
#if BATCH != 1
        auto a=op.get_left_input_cooperative_tensor<half,half,float>();
        auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
        #pragma unroll
        for(uint slice=0;slice<2*BLOCKS;slice++) {
            uint ktile=j*2*BLOCKS+slice;
#if LAYOUT==0
            device const ushort *s=w+(ktile*(N/16)+tile)*words;
#else
            device const ushort *s=w+(tile*ktiles+ktile)*words;
#endif
            half4 left=x[inputIndex0+ktile*4];
#if BATCH<=8
            half4 right=half4(0);
#else
            half4 right=x[inputIndex1+ktile*4];
#endif
#if RATE==4
#if DELIVERY==1
            // One 16-bit load per lane. The successor is already in the SIMD group.
            ushort local=s[pos];
            uint f=(uint(local)<<16) | uint(simd_shuffle(local,ushort(word_to_lane((index+1)&31u))));
#elif DELIVERY==2
            ushort local=s[lane];
            uint f=(uint(simd_shuffle(local,ushort(index)))<<16) |
                       uint(simd_shuffle(local,ushort((index+1)&31u)));
#else
            uint f=(uint(s[pos])<<16) | uint(s[(pos+1)&31u]);
#endif
            uint l=f<<8;
#else
#if DELIVERY==2 && RATE==3
            // 24 words are sufficient and all reads are in bounds.
            ushort v=s[lane%24];
            uint p=(uint(simd_shuffle(v,ushort(pos)))<<16) |
                        uint(simd_shuffle(v,ushort((pos+1)%24)));
            uint tail=uint(simd_shuffle(v,ushort((pos+2)%24)))<<16;
#elif DELIVERY==1 && RATE==3
            uint p=(uint(s[pos])<<16) | uint(s[(pos+1)%24]);
            uint tail=uint(s[(pos+2)%24])<<16;
#else
            uint p=(uint(s[pos])<<16) | uint(s[(pos+1)%words]);
            uint tail=uint(s[(pos+2)%words])<<16;
#if RATE>5
            tail |= uint(s[(pos+3)%words]);
#endif
#endif
            uint f=(p<<phase)|((tail>>1)>>(31-phase));
            uint d=phase+2*RATE;
            uint l=(p<<d)|(tail>>(32-d));
#endif
            half4 g=expand_mul1((uint4(f)>>sh)&65535u,lut);
            half4 h=expand_mul1((uint4(l)>>sh)&65535u,lut);

#if BATCH == 1
                lo=fma(float4(g),float4(left),lo);
                hi=fma(float4(h),float4(left),hi);
#else
            #pragma unroll
            for(uint v=0;v<4;v++) {
                a[8*slice+v]=g[v];
                a[8*slice+4+v]=h[v];
                b[8*slice+v]=left[v];
                b[8*slice+4+v]=right[v];
            }
#endif
        }
#if BATCH != 1
        op.run(a,b,c);
#endif
    }

#if BATCH == 1
    float2 dotPair=float2((lo.x+lo.y)+(lo.z+lo.w),(hi.x+hi.y)+(hi.z+hi.w));
    dotPair+=simd_shuffle_xor(dotPair,ushort(1));
    dotPair+=simd_shuffle_xor(dotPair,ushort(8));
#if SPLIT == 1
    if(col==0) {
        y[tile*16+row]=dotPair.x;
        y[tile*16+row+8]=dotPair.y;
    }
#else
    threadgroup float2 cacheVec[8*SPLIT];
    if(col==0)cacheVec[group*8+row]=dotPair;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(group==0 && lane<8) {
        float2 total=0;
        #pragma unroll
        for(uint i=0;i<SPLIT;i++)total+=cacheVec[i*8+lane];
        y[tile*16+lane]=total.x;
        y[tile*16+lane+8]=total.y;
    }
#endif
#else
    threadgroup float4 tmp[2*SPLIT*32];
    #pragma unroll
    for(uint z=0;z<2;z++)
        tmp[(z*SPLIT+group)*32+lane]=float4(c[4*z],c[4*z+1],c[4*z+2],c[4*z+3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t=group;t<2;t+=SPLIT) {
        float4 accum=0;
        #pragma unroll
        for(uint g=0;g<SPLIT;g++) accum+=tmp[(t*SPLIT+g)*32+lane];
        #pragma unroll
        for(uint i=0;i<4;i++) {
            uint m=col*4+i;
            if(m<BATCH) y[m*N+tile*16+row+8*t]=accum[i];
        }
    }
#endif
}

#undef RATE
#undef K
#undef N

#define RATE 4
#define K 6656
#define N 19968
kernel void mat_up(device const ushort *w [[buffer(0)]], device const half4 *x [[buffer(1)]],
                 device float* y [[buffer(2)]], device const half* lut [[buffer(3)]],
                 ushort lane [[thread_index_in_simdgroup]],ushort group [[simdgroup_index_in_threadgroup]],
                 uint tile [[threadgroup_position_in_grid]]) {
    const uint row=((lane>>2)&4)|((lane>>1)&3);
    const uint col=((lane>>2)&2)|(lane&1);
    const uint index=row*4+col;
    const uint first=index*4*RATE;
    const uint pos=first>>4;
    const uint phase=first&15;
    const uint jump=(RATE+1)/2;
    const uint4 sh=uint4(16,16-jump,16-RATE,16-RATE-jump);
    const uint ktiles=K/16;
    const uint words=8*RATE;
    const uint inputIndex0=min(row,uint(BATCH-1))*(K/4)+col;
    const uint inputIndex1=min(row+8,uint(BATCH-1))*(K/4)+col;
#if BATCH == 1
    float4 lo=0,hi=0;
#else
    using Matrix=tensor<device half,dextents<int,2>>;
    matmul2d<matmul2d_descriptor(16,16,32*BLOCKS,false,true,true,
                matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroup> op;
    auto c=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
    #pragma unroll
    for(uint i=0;i<8;i++) c[i]=0.f;
#endif
    for(uint j=group;j<ktiles/(2*BLOCKS);j+=SPLIT) {
#if BATCH != 1
        auto a=op.get_left_input_cooperative_tensor<half,half,float>();
        auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
        #pragma unroll
        for(uint slice=0;slice<2*BLOCKS;slice++) {
            uint ktile=j*2*BLOCKS+slice;
#if LAYOUT==0
            device const ushort *s=w+(ktile*(N/16)+tile)*words;
#else
            device const ushort *s=w+(tile*ktiles+ktile)*words;
#endif
            half4 left=x[inputIndex0+ktile*4];
#if BATCH<=8
            half4 right=half4(0);
#else
            half4 right=x[inputIndex1+ktile*4];
#endif
#if RATE==4
#if DELIVERY==1
            // One 16-bit load per lane. The successor is already in the SIMD group.
            ushort local=s[pos];
            uint f=(uint(local)<<16) | uint(simd_shuffle(local,ushort(word_to_lane((index+1)&31u))));
#elif DELIVERY==2
            ushort local=s[lane];
            uint f=(uint(simd_shuffle(local,ushort(index)))<<16) |
                       uint(simd_shuffle(local,ushort((index+1)&31u)));
#else
            uint f=(uint(s[pos])<<16) | uint(s[(pos+1)&31u]);
#endif
            uint l=f<<8;
#else
#if DELIVERY==2 && RATE==3
            // 24 words are sufficient and all reads are in bounds.
            ushort v=s[lane%24];
            uint p=(uint(simd_shuffle(v,ushort(pos)))<<16) |
                        uint(simd_shuffle(v,ushort((pos+1)%24)));
            uint tail=uint(simd_shuffle(v,ushort((pos+2)%24)))<<16;
#elif DELIVERY==1 && RATE==3
            uint p=(uint(s[pos])<<16) | uint(s[(pos+1)%24]);
            uint tail=uint(s[(pos+2)%24])<<16;
#else
            uint p=(uint(s[pos])<<16) | uint(s[(pos+1)%words]);
            uint tail=uint(s[(pos+2)%words])<<16;
#if RATE>5
            tail |= uint(s[(pos+3)%words]);
#endif
#endif
            uint f=(p<<phase)|((tail>>1)>>(31-phase));
            uint d=phase+2*RATE;
            uint l=(p<<d)|(tail>>(32-d));
#endif
            half4 g=expand_mul1((uint4(f)>>sh)&65535u,lut);
            half4 h=expand_mul1((uint4(l)>>sh)&65535u,lut);

#if BATCH == 1
                lo=fma(float4(g),float4(left),lo);
                hi=fma(float4(h),float4(left),hi);
#else
            #pragma unroll
            for(uint v=0;v<4;v++) {
                a[8*slice+v]=g[v];
                a[8*slice+4+v]=h[v];
                b[8*slice+v]=left[v];
                b[8*slice+4+v]=right[v];
            }
#endif
        }
#if BATCH != 1
        op.run(a,b,c);
#endif
    }

#if BATCH == 1
    float2 dotPair=float2((lo.x+lo.y)+(lo.z+lo.w),(hi.x+hi.y)+(hi.z+hi.w));
    dotPair+=simd_shuffle_xor(dotPair,ushort(1));
    dotPair+=simd_shuffle_xor(dotPair,ushort(8));
#if SPLIT == 1
    if(col==0) {
        y[tile*16+row]=dotPair.x;
        y[tile*16+row+8]=dotPair.y;
    }
#else
    threadgroup float2 cacheVec[8*SPLIT];
    if(col==0)cacheVec[group*8+row]=dotPair;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(group==0 && lane<8) {
        float2 total=0;
        #pragma unroll
        for(uint i=0;i<SPLIT;i++)total+=cacheVec[i*8+lane];
        y[tile*16+lane]=total.x;
        y[tile*16+lane+8]=total.y;
    }
#endif
#else
    threadgroup float4 tmp[2*SPLIT*32];
    #pragma unroll
    for(uint z=0;z<2;z++)
        tmp[(z*SPLIT+group)*32+lane]=float4(c[4*z],c[4*z+1],c[4*z+2],c[4*z+3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t=group;t<2;t+=SPLIT) {
        float4 accum=0;
        #pragma unroll
        for(uint g=0;g<SPLIT;g++) accum+=tmp[(t*SPLIT+g)*32+lane];
        #pragma unroll
        for(uint i=0;i<4;i++) {
            uint m=col*4+i;
            if(m<BATCH) y[m*N+tile*16+row+8*t]=accum[i];
        }
    }
#endif
}

#undef RATE
#undef K
#undef N

#define RATE 5
#define K 19968
#define N 6656
kernel void mat_down(device const ushort *w [[buffer(0)]], device const half4 *x [[buffer(1)]],
                 device float* y [[buffer(2)]], device const half* lut [[buffer(3)]],
                 ushort lane [[thread_index_in_simdgroup]],ushort group [[simdgroup_index_in_threadgroup]],
                 uint tile [[threadgroup_position_in_grid]]) {
    const uint row=((lane>>2)&4)|((lane>>1)&3);
    const uint col=((lane>>2)&2)|(lane&1);
    const uint index=row*4+col;
    const uint first=index*4*RATE;
    const uint pos=first>>4;
    const uint phase=first&15;
    const uint jump=(RATE+1)/2;
    const uint4 sh=uint4(16,16-jump,16-RATE,16-RATE-jump);
    const uint ktiles=K/16;
    const uint words=8*RATE;
    const uint inputIndex0=min(row,uint(BATCH-1))*(K/4)+col;
    const uint inputIndex1=min(row+8,uint(BATCH-1))*(K/4)+col;
#if BATCH == 1
    float4 lo=0,hi=0;
#else
    using Matrix=tensor<device half,dextents<int,2>>;
    matmul2d<matmul2d_descriptor(16,16,32*BLOCKS,false,true,true,
                matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroup> op;
    auto c=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
    #pragma unroll
    for(uint i=0;i<8;i++) c[i]=0.f;
#endif
    for(uint j=group;j<ktiles/(2*BLOCKS);j+=SPLIT) {
#if BATCH != 1
        auto a=op.get_left_input_cooperative_tensor<half,half,float>();
        auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
        #pragma unroll
        for(uint slice=0;slice<2*BLOCKS;slice++) {
            uint ktile=j*2*BLOCKS+slice;
#if LAYOUT==0
            device const ushort *s=w+(ktile*(N/16)+tile)*words;
#else
            device const ushort *s=w+(tile*ktiles+ktile)*words;
#endif
            half4 left=x[inputIndex0+ktile*4];
#if BATCH<=8
            half4 right=half4(0);
#else
            half4 right=x[inputIndex1+ktile*4];
#endif
#if RATE==4
#if DELIVERY==1
            // One 16-bit load per lane. The successor is already in the SIMD group.
            ushort local=s[pos];
            uint f=(uint(local)<<16) | uint(simd_shuffle(local,ushort(word_to_lane((index+1)&31u))));
#elif DELIVERY==2
            ushort local=s[lane];
            uint f=(uint(simd_shuffle(local,ushort(index)))<<16) |
                       uint(simd_shuffle(local,ushort((index+1)&31u)));
#else
            uint f=(uint(s[pos])<<16) | uint(s[(pos+1)&31u]);
#endif
            uint l=f<<8;
#else
#if DELIVERY==2 && RATE==3
            // 24 words are sufficient and all reads are in bounds.
            ushort v=s[lane%24];
            uint p=(uint(simd_shuffle(v,ushort(pos)))<<16) |
                        uint(simd_shuffle(v,ushort((pos+1)%24)));
            uint tail=uint(simd_shuffle(v,ushort((pos+2)%24)))<<16;
#elif DELIVERY==1 && RATE==3
            uint p=(uint(s[pos])<<16) | uint(s[(pos+1)%24]);
            uint tail=uint(s[(pos+2)%24])<<16;
#else
            uint p=(uint(s[pos])<<16) | uint(s[(pos+1)%words]);
            uint tail=uint(s[(pos+2)%words])<<16;
#if RATE>5
            tail |= uint(s[(pos+3)%words]);
#endif
#endif
            uint f=(p<<phase)|((tail>>1)>>(31-phase));
            uint d=phase+2*RATE;
            uint l=(p<<d)|(tail>>(32-d));
#endif
            half4 g=expand_mul1((uint4(f)>>sh)&65535u,lut);
            half4 h=expand_mul1((uint4(l)>>sh)&65535u,lut);

#if BATCH == 1
                lo=fma(float4(g),float4(left),lo);
                hi=fma(float4(h),float4(left),hi);
#else
            #pragma unroll
            for(uint v=0;v<4;v++) {
                a[8*slice+v]=g[v];
                a[8*slice+4+v]=h[v];
                b[8*slice+v]=left[v];
                b[8*slice+4+v]=right[v];
            }
#endif
        }
#if BATCH != 1
        op.run(a,b,c);
#endif
    }

#if BATCH == 1
    float2 dotPair=float2((lo.x+lo.y)+(lo.z+lo.w),(hi.x+hi.y)+(hi.z+hi.w));
    dotPair+=simd_shuffle_xor(dotPair,ushort(1));
    dotPair+=simd_shuffle_xor(dotPair,ushort(8));
#if SPLIT == 1
    if(col==0) {
        y[tile*16+row]=dotPair.x;
        y[tile*16+row+8]=dotPair.y;
    }
#else
    threadgroup float2 cacheVec[8*SPLIT];
    if(col==0)cacheVec[group*8+row]=dotPair;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(group==0 && lane<8) {
        float2 total=0;
        #pragma unroll
        for(uint i=0;i<SPLIT;i++)total+=cacheVec[i*8+lane];
        y[tile*16+lane]=total.x;
        y[tile*16+lane+8]=total.y;
    }
#endif
#else
    threadgroup float4 tmp[2*SPLIT*32];
    #pragma unroll
    for(uint z=0;z<2;z++)
        tmp[(z*SPLIT+group)*32+lane]=float4(c[4*z],c[4*z+1],c[4*z+2],c[4*z+3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t=group;t<2;t+=SPLIT) {
        float4 accum=0;
        #pragma unroll
        for(uint g=0;g<SPLIT;g++) accum+=tmp[(t*SPLIT+g)*32+lane];
        #pragma unroll
        for(uint i=0;i<4;i++) {
            uint m=col*4+i;
            if(m<BATCH) y[m*N+tile*16+row+8*t]=accum[i];
        }
    }
#endif
}

#undef RATE
#undef K
#undef N
