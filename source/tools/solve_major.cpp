// Compute exact KQK and KRK mate distances, credited to the stronger side.
// A non-winning cycle has no finite distance to forced checkmate.
#include "board.hpp"
#include <fstream>
#include <iostream>
using namespace nightjar;
constexpr U8 D=255;
constexpr int count3=2*64*64*64;
U8 steps[count3];
int indexOf(int a,int b,int u,int s){return a+64*b+4096*u+262144*s;}
struct Mate3{
 int kind,a,b,u,s;
 U64 controls;
 Mate3(int k,int i):kind(k),a(i&63),b((i>>6)&63),u((i>>12)&63),s(i>>18),controls(attacks(k,u,bit(a))){}
 bool legal()const{return a!=b&&a!=u&&b!=u&&!(masks::king[a]&bit(b))&&(s||!(controls&bit(b)));}
 int dist()const{
   U64 white=masks::king[a];
   if(s){
     U64 moves=masks::king[b]&~(bit(a)|white|controls);
     if(!moves)return (controls&bit(b))?0:D;
     if(moves&bit(u))return D;
     int longest=0;
     while(moves){int v=steps[indexOf(a,pop(moves),u,0)];if(v==D)return D;longest=std::max(v+1,longest);}
     return longest;
   }
   U64 kingMoves=white&~(masks::king[b]|bit(b)|bit(u));
   U64 other=controls&~bit(a);int best=D;
   while(kingMoves)best=std::min(best,1+steps[indexOf(pop(kingMoves),b,u,1)]);
   while(other)best=std::min(best,1+steps[indexOf(a,b,pop(other),1)]);
   return best;
 }
};
int main(int argc,char**argv){
  masks::init();
  std::ofstream out("net/major.bin",std::ios::binary);
  for(int k:{R,Q}){
    std::fill_n(steps,count3,D);
    int rounds=0;
    for(;;){
      int changes=0;
      for(int i=count3-1;i>=0;i--){
        Mate3 m(k,i);if(!m.legal())continue;int a=m.dist();
        if(a<steps[i]){steps[i]=U8(a);changes++;}
      }
      rounds++;if(!changes)break;
    }
    int wins=0,n=0,maxd=0;
    for(int i=0;i<count3;i++){
      Mate3 m(k,i);if(!m.legal())continue;
      if(steps[i]!=m.dist())return 3;
      if(steps[i]!=D){wins++;maxd=std::max(maxd,int(steps[i]));}n++;
    }
    std::cout<<SYMBOL[k]<<" "<<rounds<<" sweeps, "<<n<<" legal, "<<wins<<" forced mates, longest DTM "<<maxd<<"\n";
    out.write((char*)steps,count3);
  }
  return !out;
}
