#pragma once
// This header is included inside namespace nightjar::nn in eval.cpp.
// Contacts are local to a piece pair; pawn duos keep the relative rank and
// file of both pawns. File reflection follows the king, just as in the main FT.
constexpr int SX=128,DD=16,EE=32;
#ifdef NJ_SWIFT
constexpr int PAIR_BEGIN=0,LINKS=2304;
#elif defined(NJ_ANGLES)
#ifdef NJ_XRAY
constexpr int PAIR_BEGIN=36864,LINKS=43776;
#else
constexpr int PAIR_BEGIN=36864,LINKS=39168;
#endif
inline U8 directionTable[64][64];
inline const bool directionReady=[](){
 for(int i=0;i<64;i++)for(int j=0;j<64;j++){
   int x=file(j)-file(i),y=rank(j)-rank(i);
   directionTable[i][j]=U8(!x?(y>0?0:1):!y?(x>0?2:3):(x>0)+2*(y>0));
 }
 return true;
}();
#elif defined(NJ_XRAY)
constexpr int PAIR_BEGIN=9216,LINKS=16128;
#else
constexpr int PAIR_BEGIN=9216,LINKS=11520;
#endif
static_assert(H%512==0);
struct alignas(64) Branch {
 I16 edge[LINKS][SX];
 int8_t proj[8][H/4][64];
 int32_t offset[8][DD];
 float two[8][EE][EE],b2[8][EE],three[8][EE];
};
inline std::unique_ptr<Branch> branch;
#ifdef NJ_GROUPS
#include "grouping.hpp"
static_assert([](){
 bool used[H/2]={};
 for(int j=0;j<H/2;++j){
  if(permute[j]>=H/2||used[permute[j]]||(j<SX)!=(permute[j]<SX))return false;
  used[permute[j]]=true;
 }
 return true;
}());
static void groupChannels(Model& m,Branch& d){
 auto mix=[](Layer& row){
   Layer tmp=row;
   for(int a=0;a<H;a+=H/2)for(int i=0;i<H/2;i++)row.v[a+i]=tmp.v[a+permute[i]];
 };
 for(auto& t:m.ft)mix(t);
 mix(m.bias);
 for(auto& k:m.out)for(auto& side:k)mix(side);
 for(auto& row:d.edge){
   I16 tmp[SX];memcpy(tmp,row,sizeof tmp);
   for(int i=0;i<SX;i++)row[i]=tmp[permute[i]];
 }
 for(auto& mat:d.proj){
   int8_t tmp[H/4][64];memcpy(tmp,mat,sizeof tmp);
   for(int a=0;a<H;a+=H/2)for(int i=0;i<H/2;i++){
     int j=permute[i]+a,k=i+a;
     for(int t=0;t<16;t++)mat[k/4][4*t+k%4]=tmp[j/4][4*t+j%4];
   }
 }
}
#endif
inline int swapOwner(int pc){return pc<6?pc+6:pc-6;}
inline int pairIndex(int x,int y,int u,int v){
 if(file(x)>file(y)||(file(x)==file(y)&&x>y)){
   std::swap(x,y);std::swap(u,v);
 }
 return PAIR_BEGIN+(((file(x)*2+(file(x)!=file(y)))*6+rank(x)-1)*6+rank(y)-1)*4+2*u+v;
}
struct Relations{
 const I16* ptr[2][384];int n;
 void put(int w,int b){
   assert(unsigned(w)<LINKS&&unsigned(b)<LINKS);
   ptr[0][n]=branch->edge[w];ptr[1][n++]=branch->edge[b];
 }
 inline void edge(int piece,int origin,int t,int target,int w,int b){
   int x=(piece*12+target)*64+(t^w),y=(swapOwner(piece)*12+swapOwner(target))*64+(t^b);
#ifdef NJ_ANGLES
   x+=9216*directionTable[origin^w][t^w];
   y+=9216*directionTable[origin^b][t^b];
#else
   (void)origin;
#endif
   put(x,y);
 }
 inline void pair(int s,int t,int sc,int tc,int w,int b){
   put(pairIndex(s^w,t^w,sc,tc),pairIndex(s^b,t^b,1-sc,1-tc));
 }
#ifdef NJ_XRAY
 // Any one-man screen between a slider and the enemy king. A screen
 // belonging to the king is pinned. A friendly screen may discover check.
 // Recompute just these rows on every probe. They are deliberately outside
 // the incremental contact cache and remain valid after any king move.
 void screens(const Board& pos){
   const int w=pos.ks[0]&4?7:0,b=pos.ks[1]&4?63:56;
   U64 occ=pos.occ();
   for(int side=0;side<2;side++){
     int k=pos.ks[side^1];
     U64 pieces=(bishopMoves(k,0)&pos.diag(side))|(rookMoves(k,0)&pos.orth(side));
     while(pieces){
        int s=pop(pieces);U64 obstruction=masks::between[k][s]&occ;
        if(count(obstruction)!=1)continue;
        int z=first(obstruction),q=pos.sq[z],a=type(pos.sq[s])-B;
        int u=12*(a+3*side)+q,v=12*(a+3*(side^1))+swapOwner(q);
        put(PAIR_BEGIN+2304+64*u+(z^w),PAIR_BEGIN+2304+64*v+(z^b));
     }
   }
 }
#endif
 void collect(const Board& pos){
   const int w=pos.ks[0]&4?7:0,b=pos.ks[1]&4?63:56;
   n=0;U64 o=pos.occ(),pawns=pos.both(P);
   for(U64 active=PAIR_BEGIN?o:pawns;active;){
     int s=pop(active),pc=pos.sq[s];
#ifndef NJ_SWIFT
     U64 hits=attacks(pc,s,o)&o;
     while(hits){
       int t=pop(hits),q=pos.sq[t];
       edge(pc,s,t,q,w,b);
     }
#endif
     if(type(pc)==P){
       const U64 strip=FILE_A<<file(s);
       U64 near=strip|((strip&~FILE_H)<<1)|((strip&~FILE_A)>>1);
       U64 pairs=pawns&active&near;
       while(pairs){
         int t=pop(pairs),c=color(pc),d=color(pos.sq[t]);
         put(pairIndex(s^w,t^w,c,d),pairIndex(s^b,t^b,1-c,1-d));
       }
     }
   }
 }
};
// Sources that point into a changed square may gain or lose a target.
// Look through every changed square at once to find the complete union,
// then emit only the difference in directed contacts. Pawn pairs are
// canonicalized so changing both ends of a pair updates it just once.
static inline void deltaLinks(const Board& pos,const Shift& d,Relations& minus,Relations& plus){
 const int w=pos.ks[0]&4?7:0,b=pos.ks[1]&4?63:56;
 U8 was[64];std::memcpy(was,pos.sq,64);
 U64 touched=0,oldMade=0;
 for(int i=0;i<d.na;i++){
   int s=d.add[i]&63;was[s]=NONE;touched|=bit(s);
 }
 for(int i=0;i<d.nr;i++){
   int s=d.remove[i]&63;was[s]=U8(d.remove[i]>>6);touched|=bit(s);oldMade|=bit(s);
 }
 U64 after=pos.occ(),common=after&~touched,before=common|oldMade;
 U64 from=0,oldPawns=pos.both(P)&common;
 for(U64 q=touched;q;){
    int s=pop(q),old=was[s],p=pos.sq[s];
    from|=pos.allAttackers(s,common);
    if(old!=NONE){
      U64 tar=attacks(old,s,before)&before;
      while(tar){int t=pop(tar);minus.edge(old,s,t,was[t],w,b);}
      if(type(old)==P)oldPawns|=bit(s);
    }
    if(p!=NONE){
      U64 tar=attacks(p,s,after)&after;
      while(tar){int t=pop(tar);plus.edge(p,s,t,pos.sq[t],w,b);}
    }
 }
 while(from){
    int s=pop(from),p=pos.sq[s];
    U64 prev=attacks(p,s,before)&before,curr=attacks(p,s,after)&after;
    U64 difference=(prev^curr)|touched;
    for(U64 z=prev&difference;z;){int t=pop(z);minus.edge(p,s,t,was[t],w,b);}
    for(U64 z=curr&difference;z;){int t=pop(z);plus.edge(p,s,t,pos.sq[t],w,b);}
 }
 auto pairs=[&](Relations& rel,U64 pawns,const U8* sq){
   for(U64 changed=pawns&touched;changed;){
      int s=pop(changed);pawns^=bit(s);
      U64 f=FILE_A<<file(s);U64 targets=(f|((f&~FILE_H)<<1)|((f&~FILE_A)>>1))&pawns;
      while(targets){int t=pop(targets);rel.pair(s,t,color(sq[s]),color(sq[t]),w,b);}
   }
 };
 if(touched&(oldPawns|pos.both(P))){
   pairs(minus,oldPawns,was);pairs(plus,pos.both(P),pos.sq);
 }
}
struct alignas(64) Pressure {
 I16 extra[2][SX];
#ifdef NJ_SWIFT
 void makeCached(const Board& b,const Layer* first,const Layer* next,Pawns* table){
   int orientation=(b.ks[0]&4)+((b.ks[1]&4)<<1);
   Pawns& e=table[(b.pawnKey^(orientation*0x33u))&511];
   constexpr int L=SX/STRIDE;
   if(e.orientation!=orientation||e.a!=b.bb[P]||e.b!=b.bb[6+P]){
     Relations list;list.collect(b);
     e.a=b.bb[P];e.b=b.bb[6+P];e.orientation=orientation;
     for(int c=0;c<2;c++){
       Lane total[L];for(auto& x:total)x=zero();
       for(int j=0;j<list.n;++j){
          const I16* v=list.ptr[c][j];
          for(int k=0;k<L;k++)total[k]=add(total[k],read(v+k*STRIDE));
       }
       for(int k=0;k<L;k++)write(e.total[c]+k*STRIDE,total[k]);
     }
   }
   for(int a=0;a<2;a++){
     const I16* raw=a?next->v:first->v;
     for(int k=0;k<SX;k+=STRIDE)
       write(extra[a]+k,add(read(raw+k),read(e.total[b.stm^a]+k)));
   }
 }
#else
 void make(const Board& b,const Layer* first,const Layer* next,Frame* f=nullptr){
   Relations plus,minus;plus.n=minus.n=0;
   bool diff=f&&!f->root&&f[-1].threats&&
      ((f->house[0]>=BUCKETS)==(f[-1].house[0]>=BUCKETS))&&((f->house[1]>=BUCKETS)==(f[-1].house[1]>=BUCKETS));
   if(diff){if(f->change.nr)deltaLinks(b,f->change,minus,plus);}
   else if(!f||!f->threats)plus.collect(b);
   for(int a=0;a<2;a++){
      const int c=b.stm^a;
      constexpr int L=SX/STRIDE;
      Lane sums[L];const I16* raw=a?next->v:first->v;
      for(int k=0;k<L;k++)sums[k]=diff?read(f[-1].residual[c]+k*STRIDE):f&&f->threats?read(f->residual[c]+k*STRIDE):zero();
      for(int j=0;j<minus.n;j++){
         const I16* src=minus.ptr[c][j];
         for(int k=0;k<L;k++)sums[k]=sub(sums[k],read(src+k*STRIDE));
      }
      for(int j=0;j<plus.n;j++){
         const I16* src=plus.ptr[c][j];
         for(int k=0;k<L;k++)sums[k]=add(sums[k],read(src+k*STRIDE));
      }
      for(int k=0;k<L;k++){
         if(f)write(f->residual[c]+k*STRIDE,sums[k]);
         write(extra[a]+k*STRIDE,add(sums[k],read(raw+k*STRIDE)));
      }
   }
   if(f)f->threats=true;
#ifdef NJ_XRAY
   plus.n=0;plus.screens(b);
   for(int a=0;a<2;a++)for(int j=0;j<plus.n;j++){
      auto row=plus.ptr[b.stm^a][j];
      for(int u=0;u<SX;u+=STRIDE)write(extra[a]+u,add(read(extra[a]+u),read(row+u)));
   }
#endif
 }
#endif
};
#if defined(__aarch64__)
inline Lane clampVec(Lane x){return vminq_s16(vmaxq_s16(x,vdupq_n_s16(0)),vdupq_n_s16(255));}
inline uint16x8_t pairwise8(const I16* lo,const I16* hi){
 const uint16x8_t a=vreinterpretq_u16_s16(clampVec(read(lo)));
 const uint16x8_t b=vreinterpretq_u16_s16(clampVec(read(hi)));
 // Match the original 16-bit wrap followed by an unsigned logical shift.
 return vshrq_n_u16(vaddq_u16(vmulq_u16(a,b),vdupq_n_u16(255)),9);
}
inline void pack(int* out,const I16* lo,const I16* hi){
 const uint16x8_t a0=pairwise8(lo,hi),a1=pairwise8(lo+8,hi+8);
 const uint16x8_t b0=pairwise8(lo+16,hi+16),b1=pairwise8(lo+24,hi+24);
 auto* bytes=reinterpret_cast<uint8_t*>(out);
 vst1q_u8(bytes,vcombine_u8(vmovn_u16(a0),vmovn_u16(a1)));
 vst1q_u8(bytes+16,vcombine_u8(vmovn_u16(b0),vmovn_u16(b1)));
}
#elif defined(__AVX512BW__) && !defined(NJ_AVX2)
inline Lane clampVec(Lane x){return _mm512_min_epi16(_mm512_max_epi16(x,zero()),_mm512_set1_epi16(255));}
inline void pack(int* out,const I16* lo,const I16* hi){
 auto a=clampVec(read(lo)),b=clampVec(read(hi));
 auto m=_mm512_srli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(a,b),_mm512_set1_epi16(255)),9);
 _mm256_store_si256((__m256i*)out,_mm512_cvtusepi16_epi8(m));
}
#else
inline Lane clampVec(Lane x){return _mm256_min_epi16(_mm256_max_epi16(x,zero()),_mm256_set1_epi16(255));}
inline Lane pairwise(const I16* lo,const I16* hi){
 auto a=clampVec(read(lo)),b=clampVec(read(hi));
 return _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(a,b),_mm256_set1_epi16(255)),9);
}
inline void pack(int* out,const I16* lo,const I16* hi){
 auto a=pairwise(lo,hi),b=pairwise(lo+16,hi+16);
 _mm256_store_si256((__m256i*)out,_mm256_permute4x64_epi64(_mm256_packus_epi16(a,b),0xd8));
}
#endif
#if defined(NJ_FUSED)&&defined(__AVX512BW__)&&defined(__AVX512VNNI__)&&!defined(NJ_AVX2)
#define NJ_JOINT_READOUT
#endif
inline int32_t path(const Layer* a,const Layer* b,const Pressure& pressure,int k,int32_t* direct=nullptr){
 alignas(64) int data[H/4];
#ifdef NJ_JOINT_READOUT
 // The two readouts use the same clamped values. Form both in one
 // pass, with four independent integer products to hide dot latency.
 const Layer* weightsOut=net->out[k];
 Lane total[4]={zero(),zero(),zero(),zero()};
 for(int side=0;side<2;side++){
   const I16* raw=side?b->v:a->v;
   const I16* weight=weightsOut[side].v;
   for(int j=0;j<H/2;j+=64){
      #pragma GCC unroll 2
      for(int h=0;h<2;h++){
         const int off=j+32*h;
         auto lo=clampVec(read((j<SX?pressure.extra[side]:raw)+off));
         auto hi=clampVec(read(raw+H/2+off));
         auto x=_mm512_mullo_epi16(lo,read(weight+off));
         auto y=_mm512_mullo_epi16(hi,read(weight+H/2+off));
         total[h]=_mm512_dpwssd_epi32(total[h],x,lo);
         total[h+2]=_mm512_dpwssd_epi32(total[h+2],y,hi);
         auto pair=_mm512_srli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(lo,hi),_mm512_set1_epi16(255)),9);
         _mm256_store_si256((__m256i*)(data+side*(H/8)+off/4),_mm512_cvtusepi16_epi8(pair));
      }
   }
 }
 *direct=reduce(_mm512_add_epi32(_mm512_add_epi32(total[0],total[1]),_mm512_add_epi32(total[2],total[3])));
#else
 (void)direct;
 for(int side=0;side<2;side++){
   const I16* raw=side?b->v:a->v;
   for(int j=0;j<H/2;j+=32)
     pack(data+side*(H/8)+j/4,(j<SX?pressure.extra[side]:raw)+j,raw+H/2+j);
 }
#endif
 const auto& e=*branch;
 const auto& weights=e.proj[k];
 alignas(64) int32_t result[16];
#if defined(__AVX512BW__) && !defined(NJ_AVX2)
 auto v0=_mm512_load_si512(e.offset[k]),v1=zero(),v2=zero(),v3=zero();
 auto accumulate=[&](Lane s,int j){
    auto obj=_mm512_set1_epi32(data[j]),coeff=_mm512_load_si512(weights[j]);
 #if defined(__AVX512VNNI__)
    return _mm512_dpbusd_epi32(s,obj,coeff);
 #else
    return _mm512_add_epi32(s,_mm512_madd_epi16(_mm512_maddubs_epi16(obj,coeff),_mm512_set1_epi16(1)));
 #endif
 };
#ifdef NJ_SPARSE
 // Silent groups add exactly zero to every projection. Accumulate active
 // words in their original integer domain and reduce only once.
 alignas(64) unsigned active[H/4+16];int end=0;
 const auto ids=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
 for(int j=0;j<H/4;j+=16){
    auto v=_mm512_load_si512(data+j);
    auto bits=_mm512_test_epi32_mask(v,v);
    auto indices=_mm512_maskz_compress_epi32(bits,_mm512_add_epi32(ids,_mm512_set1_epi32(j)));
    _mm512_storeu_si512(active+end,indices);
    end+=std::popcount(unsigned(bits));
 }
 int j=0;
 for(;j+4<=end;j+=4){
    v0=accumulate(v0,active[j]);v1=accumulate(v1,active[j+1]);
    v2=accumulate(v2,active[j+2]);v3=accumulate(v3,active[j+3]);
 }
 for(;j<end;j++)v0=accumulate(v0,active[j]);
#else
 for(int j=0;j<H/4;j+=4){
    v0=accumulate(v0,j);v1=accumulate(v1,j+1);
    v2=accumulate(v2,j+2);v3=accumulate(v3,j+3);
 }
#endif
 _mm512_store_si512(result,_mm512_add_epi32(_mm512_add_epi32(v0,v1),_mm512_add_epi32(v2,v3)));
#elif defined(__aarch64__)
 // Each 32-bit packed feature contains four unsigned activations. Apply
 // those four values to four signed projection weights per output, using
 // widening NEON multiplies and pairwise reductions (no DotProd extension).
 auto dot4=[](int8x16_t input,int8x16_t coeff){
   const int16x8_t low=vmull_s8(vget_low_s8(input),vget_low_s8(coeff));
   const int16x8_t high=vmull_s8(vget_high_s8(input),vget_high_s8(coeff));
   return vpaddq_s32(vpaddlq_s16(low),vpaddlq_s16(high));
 };
 int32x4_t acc0=vld1q_s32(e.offset[k]);
 int32x4_t acc1=vld1q_s32(e.offset[k]+4);
 int32x4_t acc2=vld1q_s32(e.offset[k]+8);
 int32x4_t acc3=vld1q_s32(e.offset[k]+12);
 for(int j=0;j<H/4;j++){
   const int8x16_t input=vreinterpretq_s8_u32(vdupq_n_u32(U32(data[j])));
   const int8_t* row=weights[j];
   acc0=vaddq_s32(acc0,dot4(input,vld1q_s8(row)));
   acc1=vaddq_s32(acc1,dot4(input,vld1q_s8(row+16)));
   acc2=vaddq_s32(acc2,dot4(input,vld1q_s8(row+32)));
   acc3=vaddq_s32(acc3,dot4(input,vld1q_s8(row+48)));
 }
 vst1q_s32(result,acc0);vst1q_s32(result+4,acc1);
 vst1q_s32(result+8,acc2);vst1q_s32(result+12,acc3);
#else
 auto lo=_mm256_load_si256((const __m256i*)e.offset[k]),hi=_mm256_load_si256((const __m256i*)(e.offset[k]+8));
 for(int j=0;j<H/4;j++){
   auto x=_mm256_set1_epi32(data[j]);
   auto c0=_mm256_load_si256((const __m256i*)weights[j]),c1=_mm256_load_si256((const __m256i*)(weights[j]+32));
   lo=_mm256_add_epi32(lo,_mm256_madd_epi16(_mm256_maddubs_epi16(x,c0),_mm256_set1_epi16(1)));
   hi=_mm256_add_epi32(hi,_mm256_madd_epi16(_mm256_maddubs_epi16(x,c1),_mm256_set1_epi16(1)));
 }
 _mm256_store_si256((__m256i*)result,lo);_mm256_store_si256((__m256i*)(result+8),hi);
#endif
 alignas(64) float middle[32],last[32];memcpy(last,e.b2[k],sizeof last);
 for(int i=0;i<16;i++){
   float g=std::clamp(float(result[i])*(1.f/(127*512)),0.f,1.f);middle[i]=g;middle[i+16]=g*g;
 }
 for(int r=0;r<32;r++)for(int t=0;t<32;t++)last[t]+=middle[r]*e.two[k][r][t];
 float sum=0;
 for(int t=0;t<32;t++)sum+=std::clamp(last[t],0.f,1.f)*e.three[k][t];
 return int32_t(std::lrintf(denominator*sum));
}
inline int scalarBranch(const Layer x[2],int head){
 float features[EE]={},final[EE];
 const auto& m=*branch;
 for(int j=0;j<DD;j++){
    int v=m.offset[head][j];
    for(int i=0;i<H;i++){
       int side=i/(H/2),k=i%(H/2);
       int a=std::clamp<int>(x[side].v[k],0,255),b=std::clamp<int>(x[side].v[k+H/2],0,255);
       v+=((a*b+255)/512)*m.proj[head][i/4][4*j+i%4];
    }
    features[j]=std::clamp(float(v)/float(127*512),0.f,1.f);
    features[j+DD]=features[j]*features[j];
 }
 float result=0;
 for(int i=0;i<EE;i++){
   final[i]=m.b2[head][i];
   for(int t=0;t<EE;t++)final[i]+=features[t]*m.two[head][t][i];
   result+=m.three[head][i]*std::clamp(final[i],0.f,1.f);
 }
 return int32_t(std::lrintf(denominator*result));
}
