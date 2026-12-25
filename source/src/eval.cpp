#include "eval.hpp"
#include <fstream>
#include <cmath>
#include <iostream>
#include <sstream>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
namespace nightjar::nn {
#ifndef NJ_EXTERNAL
extern "C" const unsigned char nightjar_weights[],nightjar_end[];
#endif
#if defined(__aarch64__)
// ARMv8-A always includes Advanced SIMD (NEON). Keep accumulator updates in
// 128-bit signed lanes and use widening multiplies for the NNUE readout.
using Lane=int16x8_t;
struct Acc { int32x4_t low,high; };
static inline Lane read(const I16* p){return vld1q_s16(p);}
static inline void write(I16* p,Lane a){vst1q_s16(p,a);}
static inline Lane add(Lane a,Lane b){return vaddq_s16(a,b);}
static inline Lane sub(Lane a,Lane b){return vsubq_s16(a,b);}
static inline Lane zero(){return vdupq_n_s16(0);}
static inline Acc zeroAcc(){return {vdupq_n_s32(0),vdupq_n_s32(0)};}
static inline Acc product(Acc a,Lane x,Lane w){
 x=vmaxq_s16(x,vdupq_n_s16(0));
 x=vminq_s16(x,vdupq_n_s16(QA));
 const Lane xw=vmulq_s16(x,w);
 a.low=vaddq_s32(a.low,vmull_s16(vget_low_s16(x),vget_low_s16(xw)));
 a.high=vaddq_s32(a.high,vmull_s16(vget_high_s16(x),vget_high_s16(xw)));
 return a;
}
static inline int reduce(Acc a){return vaddvq_s32(vaddq_s32(a.low,a.high));}
#elif defined(__AVX512BW__) && !defined(NJ_AVX2)
using Lane=__m512i;
using Acc=Lane;
static inline Lane read(const I16* p){return _mm512_load_si512((const void*)p);}
static inline void write(I16* p,Lane a){_mm512_store_si512((void*)p,a);}
static inline Lane add(Lane a,Lane b){return _mm512_add_epi16(a,b);}
static inline Lane sub(Lane a,Lane b){return _mm512_sub_epi16(a,b);}
static inline Lane zero(){return _mm512_setzero_si512();}
static inline Acc zeroAcc(){return zero();}
static inline Acc product(Acc a,Lane x,Lane w){
 x=_mm512_max_epi16(x,zero());x=_mm512_min_epi16(x,_mm512_set1_epi16(QA));
 #if defined(__AVX512VNNI__)
 return _mm512_dpwssd_epi32(a,x,_mm512_mullo_epi16(x,w));
 #else
 return _mm512_add_epi32(a,_mm512_madd_epi16(x,_mm512_mullo_epi16(x,w)));
 #endif
}
static inline int reduce(Acc a){return _mm512_reduce_add_epi32(a);}
#else
using Lane=__m256i;
using Acc=Lane;
static inline Lane read(const I16* p){return _mm256_load_si256((const Lane*)p);}
static inline void write(I16* p,Lane a){_mm256_store_si256((Lane*)p,a);}
static inline Lane add(Lane a,Lane b){return _mm256_add_epi16(a,b);}
static inline Lane sub(Lane a,Lane b){return _mm256_sub_epi16(a,b);}
static inline Lane zero(){return _mm256_setzero_si256();}
static inline Acc zeroAcc(){return zero();}
static inline Acc product(Acc a,Lane x,Lane w){
 x=_mm256_max_epi16(x,zero());x=_mm256_min_epi16(x,_mm256_set1_epi16(QA));
 return _mm256_add_epi32(a,_mm256_madd_epi16(x,_mm256_mullo_epi16(x,w)));
}
static inline int reduce(Acc a){
 __m128i b=_mm_add_epi32(_mm256_castsi256_si128(a),_mm256_extracti128_si256(a,1));
 b=_mm_add_epi32(b,_mm_srli_si128(b,8));b=_mm_add_epi32(b,_mm_srli_si128(b,4));
 return _mm_cvtsi128_si32(b);
}
#endif
constexpr int STRIDE=sizeof(Lane)/2;
#ifdef NJ_HORIZON
#include "relations.hpp"
#endif
bool load(std::string path,std::string& why){
 constexpr size_t simple=sizeof(I16)*H*(INPUTS*BUCKETS+1+OUTPUTS*2)+sizeof(int)*OUTPUTS;
#ifdef NJ_HORIZON
 constexpr size_t bytes=simple+sizeof(Branch);
#ifdef NJ_SWIFT
 constexpr char format[]="NJUE03";
#elif defined(NJ_ANGLES) && defined(NJ_XRAY)
 constexpr char format[]="NJUE06";
#elif defined(NJ_ANGLES)
 constexpr char format[]="NJUE04";
#elif defined(NJ_XRAY)
 constexpr char format[]="NJUE05";
#else
 constexpr char format[]="NJUE02";
#endif
#else
 constexpr size_t bytes=simple;constexpr char format[]="NJUE01";
#endif
 const unsigned char* raw=nullptr;std::vector<unsigned char> memory;
 if(path.empty()||path=="<embedded>"||path=="<internal>"){
 #ifndef NJ_EXTERNAL
    if(uintptr_t(nightjar_end)-uintptr_t(nightjar_weights)!=bytes+sizeof(NetHeader)){why="Incorrect embedded network size";return false;}
    raw=nightjar_weights;
 #else
    why="This developer build requires a network";return false;
 #endif
 }else{
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f||f.tellg()!=std::streamoff(bytes+sizeof(NetHeader))){why="Cannot read matching Nightjar network: "+path;return false;}
    memory.resize(bytes+sizeof(NetHeader));f.seekg(0);f.read((char*)memory.data(),memory.size());
    if(!f){why="Short network file";return false;}raw=memory.data();
 }
 NetHeader h;memcpy(&h,raw,sizeof h);raw+=sizeof h;
 if(std::memcmp(h.id,format,7)||h.hidden!=H||h.buckets!=BUCKETS||h.heads!=OUTPUTS||h.qa!=QA||h.qb!=QB){
    why="Incompatible network architecture";return false;
 }
 U64 digest=14695981039346656037ULL;
 for(size_t i=0;i<bytes;i++)digest=(digest^raw[i])*1099511628211ULL;
 if(h.check!=digest){why="Network checksum failed";return false;}
 std::unique_ptr<Model> fresh(new Model);memcpy(fresh.get(),raw,simple);
 for(auto &head:fresh->out)for(auto &side:head)for(I16 a:side.v)if(std::abs(int(a))>127){why="Output weight outside safe range";return false;}
#ifdef NJ_HORIZON
 std::unique_ptr<Branch> other(new Branch);memcpy(other.get(),raw+simple,sizeof(Branch));
 for(auto& stack:other->two)for(auto& row:stack)for(float w:row)
  if(!std::isfinite(w)||std::abs(w)>3.f){why="Invalid residual layer";return false;}
 for(int k=0;k<8;k++)for(int i=0;i<EE;i++){
    float p=other->b2[k][i],q=other->three[k][i];
    if(!std::isfinite(p)||!std::isfinite(q)||std::abs(p)>3||std::abs(q)>3){why="Invalid residual coefficients";return false;}
 }
#ifdef NJ_GROUPS
 groupChannels(*fresh,*other);
#endif
 branch=std::move(other);
#endif
 net=std::move(fresh);header=h;return true;
}
template<int SUBS,int ADDS>static inline void update(Layer& target,const Layer& parent,const Shift& diff,int c,int h){
 const I16* rm0=feature(diff.remove[0],c,h).v,*ad0=feature(diff.add[0],c,h).v;
 const I16* rm1=nullptr,*ad1=nullptr;
 if constexpr(SUBS==2)rm1=feature(diff.remove[1],c,h).v;
 if constexpr(ADDS==2)ad1=feature(diff.add[1],c,h).v;
 for(int i=0;i<H;i+=STRIDE){
    Lane a=add(sub(read(parent.v+i),read(rm0+i)),read(ad0+i));
    if constexpr(SUBS==2)a=sub(a,read(rm1+i));
    if constexpr(ADDS==2)a=add(a,read(ad1+i));
    write(target.v+i,a);
 }
}
void Accumulators::clear(){
#ifdef NJ_SWIFT
 for(auto& p:memory)p.orientation=-1;
#endif
 for(auto& list:old)for(auto& e:list){std::memset(e.map,0,sizeof e.map);e.sum=net->bias;}
}
void Accumulators::rebuild(Frame* f,const Board& b,int c){
 int h=f->house[c];Reuse& prev=old[c][h];const I16* put[32],*take[32];int na=0,nr=0;
 for(int pc=0;pc<12;pc++){
    U64 after=b.bb[pc],before=prev.map[pc];
    for(U64 m=after&~before;m;)put[na++]=feature(pc*64+pop(m),c,h).v;
    for(U64 m=before&~after;m;)take[nr++]=feature(pc*64+pop(m),c,h).v;
    prev.map[pc]=after;
 }
 constexpr int W=8;
 for(int k=0;k<H;k+=STRIDE*W){
   Lane a[W];
   for(int t=0;t<W;t++)a[t]=read(prev.sum.v+k+t*STRIDE);
   for(int i=0;i<nr;i++)for(int t=0;t<W;t++)a[t]=sub(a[t],read(take[i]+k+t*STRIDE));
   for(int i=0;i<na;i++)for(int t=0;t<W;t++)a[t]=add(a[t],read(put[i]+k+t*STRIDE));
   for(int t=0;t<W;t++){
     write(prev.sum.v+k+t*STRIDE,a[t]);write(f->sum[c].v+k+t*STRIDE,a[t]);
   }
 }
 f->ready[c]=true;
}
const Layer* Accumulators::materialize(Frame* f,const Board& b,int c){
 if(f->ready[c])return &f->sum[c];
 int key=f->house[c];Frame* u=f;
 while(!u->ready[c]){
   if(u->root||(u-1)->house[c]!=key||f-u>=4){rebuild(f,b,c);return &f->sum[c];}
   --u;
 }
 while(u!=f){
   const Layer& par=u->sum[c];++u;const Shift& d=u->change;
   Layer& dst=u->sum[c];
   if(d.nr==1)update<1,1>(dst,par,d,c,key);
   else if(d.nr==2){
    if(d.na==1)update<2,1>(dst,par,d,c,key);
    else update<2,2>(dst,par,d,c,key);
   }else dst=par;
   u->ready[c]=true;
 }
 return &f->sum[c];
}
int32_t Accumulators::evaluate(int ply,const Board& b){
 Frame* f=&stack[ply];const Layer* a=materialize(f,b,b.stm),*z=materialize(f,b,b.stm^1);
 int head=outIndex(count(b.occ()));
 const auto& o=net->out[head];
 Acc left=zeroAcc(),right=zeroAcc();int32_t extra=0;
#ifdef NJ_HORIZON
 Pressure p;
#ifdef NJ_SWIFT
 p.makeCached(b,a,z,memory);
#else
 p.make(b,a,z,f);
#endif
#ifdef NJ_JOINT_READOUT
 int32_t direct=0;
 extra=path(a,z,p,head,&direct);
 return int32_t(U32(direct)+U32(extra)+U32(net->outB[head]));
#else
 extra=path(a,z,p,head);
 for(int i=0;i<SX;i+=STRIDE){
    left=product(left,read(p.extra[0]+i),read(o[0].v+i));
    right=product(right,read(p.extra[1]+i),read(o[1].v+i));
 }
#endif
 constexpr int begin=SX;
#else
 constexpr int begin=0;
#endif
 for(int i=begin;i<H;i+=STRIDE){
    left=product(left,read(a->v+i),read(o[0].v+i));
    right=product(right,read(z->v+i),read(o[1].v+i));
 }
 return int32_t(U32(reduce(left))+U32(reduce(right))+U32(net->outB[head])+U32(extra));
}
int32_t Accumulators::slow(const Board& b){
 int idx=outIndex(count(b.occ()));long long value=net->outB[idx];
#ifdef NJ_HORIZON
 Relations rel;rel.collect(b);Layer output[2];
#ifdef NJ_XRAY
 rel.screens(b);
#endif
#endif
 for(int s=0;s<2;s++){
  int c=b.stm^s,h=slot(b.ks[c],c);
  Layer x=net->bias;
  for(U64 m=b.occ();m;){
    int a=pop(m);const Layer& f=feature(64*b.sq[a]+a,c,h);
    for(int i=0;i<H;i++)x.v[i]=I16(x.v[i]+f.v[i]);
  }
#ifdef NJ_HORIZON
  for(int i=0;i<rel.n;i++)for(int j=0;j<SX;j++)x.v[j]=I16(x.v[j]+rel.ptr[c][i][j]);
  output[s]=x;
#endif
  for(int i=0;i<H;i++){int u=std::clamp<int>(x.v[i],0,QA);value+=u*u*net->out[idx][s].v[i];}
 }
#ifdef NJ_HORIZON
 value+=scalarBranch(output,idx);
#endif
 return int32_t(value);
}
}

