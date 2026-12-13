#pragma once
#include "board.hpp"
#include <memory>
#include <span>
#ifndef NJ_WIDTH
#define NJ_WIDTH 768
#endif
#ifndef NJ_BUCKETS
#define NJ_BUCKETS 16
#endif
namespace nightjar::nn {
constexpr int H=NJ_WIDTH, BUCKETS=NJ_BUCKETS, OUTPUTS=8, INPUTS=768,QA=255,QB=160;
constexpr int denominator=QA*QA*QB;
static_assert(H%128==0);
struct alignas(64) Layer{I16 v[H];};
struct Model {
 Layer ft[BUCKETS*INPUTS],bias,out[OUTPUTS][2];int outB[OUTPUTS];
};
struct NetHeader{char id[8];int hidden,buckets,heads,qa,qb,step;U64 check;};
static_assert(sizeof(NetHeader)==40);
inline std::unique_ptr<Model> net;
inline NetHeader header{};
bool load(std::string path,std::string& why);
inline int slot(int k,int side){
 int sq=relative(side,k);
 int r=rank(sq),x=(sq^(sq&4?7:0))&3;
 int b=r<2?r*4+x:r<4?8+2*(r-2)+x/2:r<6?12+x/2:14+x/2;
 return b%BUCKETS+(sq&4?BUCKETS:0);
}
inline int outIndex(int cnt){return std::max(0,cnt-5)*OUTPUTS/28;}
inline const Layer& feature(int item,int who,int key){
 const int orient=(who?56:0)^(key>=BUCKETS?7:0);
 if(who)item+=item<384?384:-384;
 return net->ft[(key%BUCKETS)*INPUTS+(item^orient)];
}
struct Frame {
 Shift change;
 U8 house[2];bool ready[2];bool root;
#ifdef NJ_HORIZON
 bool threats=false;
 alignas(64) I16 residual[2][128];
#endif
 Layer sum[2];
 void set(const Board& b,bool initial=false){
   ready[0]=ready[1]=false;root=initial;
   house[0]=U8(slot(b.ks[0],0));house[1]=U8(slot(b.ks[1],1));
   if(initial)change.clear();
#ifdef NJ_HORIZON
   threats=false;
#endif
 }
};
struct Reuse{U64 map[12]; Layer sum;};
#ifdef NJ_SWIFT
struct alignas(64) Pawns{
  U64 a,b;int orientation;
  alignas(64) I16 total[2][128];
};
#endif
class Accumulators {
 Reuse old[2][2*BUCKETS];
#ifdef NJ_SWIFT
 Pawns memory[512];
#endif
 void rebuild(Frame* frame,const Board& pos,int c);
 const Layer* materialize(Frame* frame,const Board& pos,int c);
 public:
 Frame stack[HEIGHT+PAD+4];
 void clear();
 int32_t evaluate(int ply,const Board& b);
 static int32_t slow(const Board&);
 static int cp(int32_t raw,int multiplier){return int(std::clamp<int64_t>((int64_t(raw)*multiplier)/denominator,-3100LL,3100LL));}
};
}

