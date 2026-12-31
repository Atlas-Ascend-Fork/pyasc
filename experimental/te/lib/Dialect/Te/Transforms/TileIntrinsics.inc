/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Target leaf operations, emitted once per module. The MLIR lowering supplies
// every address, bank, job predicate, synchronization edge and loop.
static constexpr StringLiteral intrinsics = R"TE(
#include "kernel_operator.h"
#include "c_api/asc_simd.h"
namespace pytile {
using bf = bfloat16_t;
using namespace AscendC;
template<int Allowed,int Causal,int Paired>
__aicore__ inline bool valid(int pages,int groups,int f,int g){
    if((unsigned)f>3 || (unsigned)g>3 || !(Allowed & (1<<(4*f+g)))) return false;
    if(pages<2 || pages>512 || groups<1 || groups>64) return false;
    int rows=Causal?pages*groups:groups;
    return rows>=2 && rows<4096 && ((Causal && !Paired) || !(pages&1)) && (!Paired || !(rows&1));
}
struct Counter { int n; };
__aicore__ inline Counter counter(){return {0};}
__aicore__ inline int take(Counter &x){return x.n++;}
__aicore__ inline int total(Counter &x){return x.n;}
struct Cursor {int row, pos, end;};
__aicore__ inline Cursor begin(int extent) {return {0,0,extent};}
__aicore__ inline int row(Cursor &c){return c.row;}
__aicore__ inline int offset(Cursor &c){return c.pos;}
__aicore__ inline int bound(Cursor &c){return c.end;}
template<int Causal,int Paired>
__aicore__ inline void advance(Cursor &c,int pages){
    if constexpr(Paired) {
        if(!(c.row&1)) {++c.row; if constexpr(Causal) ++c.end; return;}
    }
    c.pos+=2;
    if(c.pos>=c.end){
        ++c.row; c.pos=0;
        if constexpr(Causal) c.end=c.end==pages?1:c.end+1;
    } else if constexpr(Paired) {
        --c.row;
        if constexpr(Causal)--c.end;
    }
}
__aicore__ inline int core(){return (int)block_idx;}
__aicore__ inline int sub(){return asc_get_sub_block_id();}
__aicore__ inline void setup(){
    asc_set_l0c_copy_nz_para(1,0,0);
    asc_set_gm2l1_nz_para(1,1,128,0);
}
template<int A>
__aicore__ inline void nd(__gm__ bf* input,int page,int slot){
    GlobalTensor<bf> tensor;
    tensor.SetGlobalBuffer(input+page*16384);
    LocalTensor<bf> tile(A?TPosition::A1:TPosition::B1,0,229376);
    Nd2NzParams layout{1,128,128,0,128,128,1,0};
    DataCopy(tile[slot*16384],tensor,layout);
}
__aicore__ inline void dn(__gm__ bf* input,int page,int slot){
    asc_copy_gm2l1_dn2nz((__cbuf__ bf*)(uintptr_t)(slot*32768),input+page*16384,256,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,128,128,0,false);
}
template<int A>
__aicore__ inline void stage(int slot,int lane){
    LocalTensor<bf> l1(A?TPosition::A1:TPosition::B1,0,229376);
    LocalTensor<bf> l0(A?TPosition::A2:TPosition::B2,0,32768);
    LoadData2DParams ld{0,64,1,0,0,false,0};
    LoadData(l0[lane*16384],l1[slot*16384],ld);
}
__aicore__ inline void product(int bank,int lane,bool init){
    LocalTensor<bf> a(TPosition::A2,0,32768), b(TPosition::B2,0,32768);
    LocalTensor<float> c(TPosition::CO1,0,65536);
    MmadParams mm{128,128,128,0,false,true};
    mm.cmatrixInitVal=init;
    Mmad(c[bank*16384],a[lane*16384],b[lane*16384],mm);
}
__aicore__ inline void split(int addr,int bank){
    asc_copy_l0c2ub((__ubuf__ float*)(uintptr_t)addr,(__cc__ float*)(uintptr_t)(bank*65536),
        128,128,128,128,0,static_cast<asc_dual_dst_mode>(1),static_cast<asc_unit_flag_mode>(0),
        static_cast<asc_quant_mode>(0),static_cast<asc_relu_pre_mode>(0),0,1,0,0);
}
__aicore__ inline void store(__gm__ bf* dst,int page,int bank){
    asc_copy_l0c2gm(dst+page*16384,(__cc__ float*)(uintptr_t)(bank*65536),
        128,128,128,128,asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,asc_unit_flag_mode::DISABLE,
        asc_quant_mode::F322BF16,asc_relu_pre_mode::NONE,false,true,false,false);
}
__aicore__ inline void send(int slot,int side,int addr,int count){
    asc_copy_ub2l1((__cbuf__ bf*)(uintptr_t)(slot*32768+2048*side),
        (__ubuf__ bf*)(uintptr_t)addr,8*count,64,1,64);
}
__aicore__ inline void write(__gm__ bf* dst,int page,int side,int addr){
    asc_copy_ub2gm_align((__gm__ uint8_t*)(dst+page*16384+8192*side),
        (__ubuf__ uint8_t*)(uintptr_t)addr,16384);
}
__aicore__ inline void drain(){PipeBarrier<PIPE_ALL>();}
#if defined(__DAV_VEC__) || defined(__DAV_C310_VEC__)
using namespace AscendC::Reg;
static constexpr CastTrait rounding={RegLayout::ZERO,SatMode::NO_SAT,
    MaskMergeMode::ZEROING,AscendC::RoundMode::CAST_RINT};
#endif
)TE";

// Emit vector register instructions for a tile shape and recurrence. The two
// half rows are packed to a padded NZ layout before returning to L1.
static void vfWeights(llvm::raw_ostream& s, const Plan& p, int width, bool first, bool last, StringRef name)
{
    s << "__aicore__ inline void " << name
      << "(int a,int b,int pack,int state,int aux,int side){\n"
         "#if defined(__DAV_VEC__) || defined(__DAV_C310_VEC__)\n"
         "__ubuf__ float* x0=(__ubuf__ float*)(uintptr_t)a;\n"
         "__ubuf__ float* x1=(__ubuf__ float*)(uintptr_t)b;\n"
         "__ubuf__ float* st=(__ubuf__ float*)(uintptr_t)state;\n"
         "__ubuf__ float* tmp=(__ubuf__ float*)(uintptr_t)aux;\n"
         "__ubuf__ uint16_t* dst=(__ubuf__ uint16_t*)(uintptr_t)pack;\n"
         "__VEC_SCOPE__ {\n"
         "MaskReg all=CreateMask<float,MaskPattern::ALL>();\n"
         "MaskReg full=CreateMask<uint16_t,MaskPattern::ALL>();\n";
    if (p.causal && last)
        s << "RegTensor<float> masked; Duplicate(masked," << (p.online ? "-1.e30f" : "0.f") << ",all);\n";
    s << "for(uint16_t r=0;r<64;++r){\n";
    for (int i = 0; i < 2 * width; ++i) {
        s << "RegTensor<float> x" << i + 2 << ";LoadAlign(x" << i + 2 << ",x" << i / 2 << "+128*r+" << 64 * (i % 2)
          << ");\n";
        if (p.scale != 1)
            s << "Muls(x" << i + 2 << ",x" << i + 2 << "," << llvm::format("%.16ef", double(p.scale)) << ",all);\n";
    }
    if (p.causal && last) {
        s << "uint32_t remain=side*64+r+1;\n";
        for (int i = 2 * width; i < 2 * width + 2; ++i)
            s << "MaskReg m" << i << "=UpdateMask<float>(remain);Select(x" << i << ",x" << i << ",masked,m" << i
              << ");\n";
    }
    auto fold = [&](StringRef op, StringRef dst) {
        s << "{RegTensor<float> a0,a1; " << op << "(a0,x2,x3,all);\n";
        if (width == 2)
            s << op << "(a1,x4,x5,all);" << op << "(a0,a0,a1,all);\n";
        s << "Reduce" << (op == "Add" ? "Sum" : "Max") << "(" << dst << ",a0,all);}\n";
    };
    if (p.online) {
        s << "RegTensor<float> mx,sum,prev,lambda,denom;\n";
        fold("Max", "mx");
        s << "Duplicate(mx,mx,all);\n";
        if (!first)
            s << R"TE(
LoadAlign<float,LoadDist::DIST_BRC_B32>(prev,st+r);
Max(mx,mx,prev,all);
ExpSub(lambda,prev,mx,all);
StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>(tmp+r,lambda,all);
)TE";
        for (int i = 2; i < 2 * width + 2; ++i)
            s << "ExpSub(x" << i << ",x" << i << ",mx,all);\n";
        fold("Add", "sum");
        if (!first)
            s << "LoadAlign<float,LoadDist::DIST_BRC_B32>(denom,st+64+r);"
                 "Mul(denom,denom,lambda,all);Add(sum,sum,denom,all);\n";
        if (!last)
            s << "StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>(st+r,mx,all);\n";
        s << "StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>(" << (last ? "tmp" : "st") << "+64+r,sum,all);\n";
    } else {
        for (int i = 2; i < 2 * width + 2; ++i)
            s << "RegTensor<float> t" << i << ";Muls(t" << i << ",x" << i << ",-1.f,all);\n";
        for (int i = 2; i < 2 * width + 2; ++i)
            s << "Exp(t" << i << ",t" << i << ",all);\n";
        for (int i = 2; i < 2 * width + 2; ++i)
            s << "Adds(t" << i << ",t" << i << ",1.f,all);\n";
        for (int i = 2; i < 2 * width + 2; ++i)
            s << "Div(x" << i << ",x" << i << ",t" << i << ",all);\n";
    }
    s << "RegTensor<bf> lo,hi; RegTensor<uint16_t> data,spare;\n";
    for (int i = 0; i < width; ++i) {
        s << "Cast<bf,float,rounding>(lo,x" << 2 * i + 2 << ",all);Cast<bf,float,rounding>(hi,x" << 2 * i + 3
          << ",all);\n"
             "DeInterleave(data,spare,(RegTensor<uint16_t>&)lo,(RegTensor<uint16_t>&)hi);\n"
             "StoreAlign<uint16_t,DataCopyMode::DATA_BLOCK_COPY>(dst+"
          << 8320 * i << "+r*16,data,65,full);\n";
    }
    s << "}}\n#endif\n}\n";
}

static void vfCombine(llvm::raw_ostream& s, const Plan& p, bool first, bool last, StringRef name)
{
    s << "__aicore__ inline void " << name << R"TE((int cur,int prev,int aux,int dst,int pages){
#if defined(__DAV_VEC__) || defined(__DAV_C310_VEC__)
__ubuf__ float* a=(__ubuf__ float*)(uintptr_t)cur;
__ubuf__ float* b=(__ubuf__ float*)(uintptr_t)prev;
__ubuf__ float* tmp=(__ubuf__ float*)(uintptr_t)aux;
__ubuf__ bf* y=(__ubuf__ bf*)(uintptr_t)dst;
float scale=1.f/(pages*128);
__VEC_SCOPE__ {
MaskReg all=CreateMask<float,MaskPattern::ALL>();
for(uint16_t r=0;r<64;++r){
RegTensor<float> x0,x1,d,lambda;
LoadAlign(x0,a+r*128);
LoadAlign(x1,a+r*128+64);
)TE";
    if (!first)
        s << R"TE(
RegTensor<float> y0,y1;
LoadAlign<float,LoadDist::DIST_BRC_B32>(lambda,tmp+r);
LoadAlign(y0,b+r*128);
LoadAlign(y1,b+r*128+64);
Mul(y0,y0,lambda,all);
Mul(y1,y1,lambda,all);
Add(x0,x0,y0,all);
Add(x1,x1,y1,all);
)TE";
    if (last && p.online)
        s << "LoadAlign<float,LoadDist::DIST_BRC_B32>(d,tmp+64+r);\n";
    for (int i = 0; i < 2; ++i) {
        if (!last) {
            s << "StoreAlign(a+128*r+" << i * 64 << ",x" << i << ",all);\n";
            continue;
        }
        if (p.online)
            s << "Div(x" << i << ",x" << i << ",d,all);\n";
        if (p.divide)
            s << "Muls(x" << i << ",x" << i << ",scale,all);\n";
        s << "RegTensor<bf> v" << i << ";Cast<bf,float,rounding>(v" << i << ",x" << i
          << ",all);"
             "StoreAlign<bf,StoreDist::DIST_PACK_B32>(y+128*r+"
          << i * 64 << ",v" << i << ",all);\n";
    }
    s << "}}\n#endif\n}\n";
}
