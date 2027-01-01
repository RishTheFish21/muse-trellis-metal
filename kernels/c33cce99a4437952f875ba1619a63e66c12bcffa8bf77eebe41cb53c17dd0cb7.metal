#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define BATCH 16
#define SPLIT 4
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

// Gather the three independent row orders outside the matrix loops.
kernel void restore(device const float4 *g [[buffer(0)]],device const float4 *u [[buffer(1)]],
                    device const half4 *gv [[buffer(2)]],device const half4 *uv [[buffer(3)]],
                    device const ushort4 *gmap [[buffer(4)]],device const ushort4 *umap [[buffer(5)]],
                    device float *p [[buffer(6)]],device float *q [[buffer(7)]],
                    uint i [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint width=19968;
    uint j=i%(width/4),base=(i/(width/4))*width;
    float4 a=butterfly(g[i],lane)*float4(gv[j]);
    float4 b=butterfly(u[i],lane)*float4(uv[j]);
    ushort4 x=gmap[j],y=umap[j];
    #pragma unroll
    for(uint k=0;k<4;k++){
        p[base+x[k]]=a[k];
        q[base+y[k]]=b[k];
    }
}

kernel void gate_lift(device const float4 *g [[buffer(0)]],device const float4 *u [[buffer(1)]],
                      device const half4 *du [[buffer(2)]],device half2 *z [[buffer(3)]],
                      uint i [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    float4 a=g[i];
    pack_input(z,i,butterfly((a/(1.f+exp(-a)))*u[i]*float4(du[i%(19968/4)]),lane));
}

kernel void lower(device const float4 *w [[buffer(0)]], device const half4 *v [[buffer(1)]],
                  device float4 *y [[buffer(2)]],
                  uint i [[thread_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    y[i]=butterfly(w[i],lane)*float4(v[i%(6656/4)]);
}


#define K 6656
#define N 19968
kernel void mat_gate(device const ushort *w [[buffer(0)]], device const half4 *x [[buffer(1)]],
                     device float* y [[buffer(2)]], device const half* lut [[buffer(3)]],
                     ushort lane [[thread_index_in_simdgroup]],ushort group [[simdgroup_index_in_threadgroup]],
                     uint tile [[threadgroup_position_in_grid]]) {
    const uint row=((lane>>2)&4)|((lane>>1)&3);
    const uint col=((lane>>2)&2)|(lane&1);
    const uint index=row*4+col;
    const uint inputIndex0=min(row,uint(BATCH-1))*(K/4)+col;
    const uint inputIndex1=min(row+8,uint(BATCH-1))*(K/4)+col;
#if BATCH == 1
    float4 lo=0,hi=0;
#else
    using Matrix=tensor<device half,dextents<int,2>>;
    matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
                matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroup> op;
    auto c=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
    #pragma unroll
    for(uint i=0;i<8;i++) c[i]=0.f;
#endif
    
#define RATE 5
#define BOOK 5376
#define STATE_BITS 3
#define START_ROW 0
#define START_COL 0
#define ZONE_K 6656
#define ZONE_N 1280
#define START_WORD 0

    if(tile>=0u && tile<80u) {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 4
#define BOOK 1280
#define STATE_BITS 4
#define START_ROW 1280
#define START_COL 0
#define ZONE_K 6656
#define ZONE_N 2560
#define START_WORD 1331200

    if(tile>=80u && tile<240u) {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 3
#define BOOK 256
#define STATE_BITS 4
#define START_ROW 3840
#define START_COL 0
#define ZONE_K 6656
#define ZONE_N 4608
#define START_WORD 3461120

    if(tile>=240u && tile<528u) {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 2
#define BOOK 0
#define STATE_BITS 4
#define START_ROW 8448
#define START_COL 0
#define ZONE_K 6656
#define ZONE_N 11520
#define START_WORD 6336512

    if(tile>=528u && tile<1248u) {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE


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
    for(uint t=group;t<2;t+=SPLIT){
        float4 accum=0;
        #pragma unroll
        for(uint g=0;g<SPLIT;g++) accum+=tmp[(t*SPLIT+g)*32+lane];
        #pragma unroll
        for(uint i=0;i<4;i++){
            uint m=col*4+i;
            if(m<BATCH) y[m*N+tile*16+row+8*t]=accum[i];
        }
    }
#endif
}

#undef N
#undef K

#define K 6656
#define N 19968
kernel void mat_up(device const ushort *w [[buffer(0)]], device const half4 *x [[buffer(1)]],
                     device float* y [[buffer(2)]], device const half* lut [[buffer(3)]],
                     ushort lane [[thread_index_in_simdgroup]],ushort group [[simdgroup_index_in_threadgroup]],
                     uint tile [[threadgroup_position_in_grid]]) {
    const uint row=((lane>>2)&4)|((lane>>1)&3);
    const uint col=((lane>>2)&2)|(lane&1);
    const uint index=row*4+col;
    const uint inputIndex0=min(row,uint(BATCH-1))*(K/4)+col;
    const uint inputIndex1=min(row+8,uint(BATCH-1))*(K/4)+col;
#if BATCH == 1
    float4 lo=0,hi=0;
#else
    using Matrix=tensor<device half,dextents<int,2>>;
    matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
                matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroup> op;
    auto c=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
    #pragma unroll
    for(uint i=0;i<8;i++) c[i]=0.f;
#endif
    
#define RATE 5
#define BOOK 5376
#define STATE_BITS 3
#define START_ROW 0
#define START_COL 0
#define ZONE_K 6656
#define ZONE_N 1152
#define START_WORD 0

    if(tile>=0u && tile<72u) {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 4
#define BOOK 1280
#define STATE_BITS 4
#define START_ROW 1152
#define START_COL 0
#define ZONE_K 6656
#define ZONE_N 2944
#define START_WORD 1198080

    if(tile>=72u && tile<256u) {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 3
#define BOOK 256
#define STATE_BITS 4
#define START_ROW 4096
#define START_COL 0
#define ZONE_K 6656
#define ZONE_N 9216
#define START_WORD 3647488

    if(tile>=256u && tile<832u) {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 2
#define BOOK 0
#define STATE_BITS 4
#define START_ROW 13312
#define START_COL 0
#define ZONE_K 6656
#define ZONE_N 6656
#define START_WORD 9398272

    if(tile>=832u && tile<1248u) {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE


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
    for(uint t=group;t<2;t+=SPLIT){
        float4 accum=0;
        #pragma unroll
        for(uint g=0;g<SPLIT;g++) accum+=tmp[(t*SPLIT+g)*32+lane];
        #pragma unroll
        for(uint i=0;i<4;i++){
            uint m=col*4+i;
            if(m<BATCH) y[m*N+tile*16+row+8*t]=accum[i];
        }
    }
#endif
}

#undef N
#undef K

#define K 19968
#define N 6656
kernel void mat_down(device const ushort *w [[buffer(0)]], device const half4 *x [[buffer(1)]],
                     device float* y [[buffer(2)]], device const half* lut [[buffer(3)]],
                     ushort lane [[thread_index_in_simdgroup]],ushort group [[simdgroup_index_in_threadgroup]],
                     uint tile [[threadgroup_position_in_grid]]) {
    const uint row=((lane>>2)&4)|((lane>>1)&3);
    const uint col=((lane>>2)&2)|(lane&1);
    const uint index=row*4+col;
    const uint inputIndex0=min(row,uint(BATCH-1))*(K/4)+col;
    const uint inputIndex1=min(row+8,uint(BATCH-1))*(K/4)+col;
#if BATCH == 1
    float4 lo=0,hi=0;
#else
    using Matrix=tensor<device half,dextents<int,2>>;
    matmul2d<matmul2d_descriptor(16,16,32,false,true,true,
                matmul2d_descriptor::mode::multiply_accumulate),execution_simdgroup> op;
    auto c=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
    #pragma unroll
    for(uint i=0;i<8;i++) c[i]=0.f;
#endif
    
#define RATE 5
#define BOOK 5376
#define STATE_BITS 3
#define START_ROW 0
#define START_COL 0
#define ZONE_K 3968
#define ZONE_N 6656
#define START_WORD 0

     {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 4
#define BOOK 1280
#define STATE_BITS 4
#define START_ROW 0
#define START_COL 3968
#define ZONE_K 3456
#define ZONE_N 6656
#define START_WORD 4126720

     {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 3
#define BOOK 256
#define STATE_BITS 4
#define START_ROW 0
#define START_COL 7424
#define ZONE_K 8448
#define ZONE_N 6656
#define START_WORD 7002112

     {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE

#define RATE 2
#define BOOK 0
#define STATE_BITS 4
#define START_ROW 0
#define START_COL 15872
#define ZONE_K 4096
#define ZONE_N 6656
#define START_WORD 12273664

     {
        constexpr uint words=RATE*8;
        #pragma unroll 2
for(uint j=group;j<ZONE_K/32;j+=SPLIT) {
            // PAIR: both K tiles share these 32 lane-local addresses.
            constexpr uint pbits=4*RATE;
            constexpr uint mbits=2*RATE+STATE_BITS;
            constexpr uint msk=(1u<<mbits)-1;
            const uint q=(index+1)&31;
            const ushort successor=ushort((q&17u)|((q&12u)>>1)|((q&2u)<<2));
            const uint pair_id=(tile-START_ROW/16)*(ZONE_K/32)+j;
            device const ushort *s=w+START_WORD+pair_id*(words*2);
#if RATE<=3
            const uint base=s[lane];
            constexpr uint lowbits=16;
#else
            const uint base=((device const uint *)s)[lane];
            constexpr uint lowbits=32;
#endif
#if RATE==3 || RATE==5
            const uint spill=((device const uchar *)s)[4*lowbits+lane];
#else
            const uint spill=0;
#endif
            const uint next=simd_shuffle(base,successor);
            const uint lhs=(base & ((1u<<pbits)-1))|(next<<pbits);
            const uint rhs=(base>>pbits)|(spill<<(lowbits-pbits))|((next>>pbits)<<pbits);

#if BATCH != 1
            auto a=op.get_left_input_cooperative_tensor<half,half,float>();
            auto b=op.get_right_input_cooperative_tensor<half,half,float>();
#endif
            #pragma unroll
            for(uint slice=0;slice<2;slice++) {
                uint ktile=j*2+slice;

                half4 left=x[inputIndex0+ktile*4+START_COL/4];
#if BATCH<=8
                half4 right=half4(0);
#else
                half4 right=x[inputIndex1+ktile*4+START_COL/4];
#endif
                
                const uint bits=(slice==0?lhs:rhs);
                device const half4 *dictionary=(device const half4*)lut;
                half4 g=dictionary[BOOK+(bits&msk)];
                half4 h=dictionary[BOOK+((bits>>(2*RATE))&msk)];


#if BATCH == 1
                lo.x+=dot(float4(g),float4(left));
                hi.x+=dot(float4(h),float4(left));
#else
                #pragma unroll
                for(uint v=0;v<4;v++){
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
    }
    
#undef START_WORD
#undef ZONE_N
#undef ZONE_K
#undef START_COL
#undef START_ROW
#undef STATE_BITS
#undef BOOK
#undef RATE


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
    for(uint t=group;t<2;t+=SPLIT){
        float4 accum=0;
        #pragma unroll
        for(uint g=0;g<SPLIT;g++) accum+=tmp[(t*SPLIT+g)*32+lane];
        #pragma unroll
        for(uint i=0;i<4;i++){
            uint m=col*4+i;
            if(m<BATCH) y[m*N+tile*16+row+8*t]=accum[i];
        }
    }
#endif
}

#undef N
#undef K
