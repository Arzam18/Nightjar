// Exhaustive KPK retrograde analysis. Canonical White pawn on the a-d files;
// distance is to a winning reset of the clock, or checkmate, assuming optimal play.
#include "board.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <fstream>
using namespace nightjar;
constexpr U8 UNKNOWN=255;
constexpr int S=24*2*64*64;
std::array<U8,S> distanceMap;
int state(int a,int b,int p,int turn){return a+(b<<6)+(turn<<12)+(((rank(p)-1)*4+file(p))<<13);}
struct Diagram{
 int a,b,p,mover;
 Diagram(int i):a(i&63),b((i>>6)&63),p(8+((i>>13)/4)*8+((i>>13)&3)),mover((i>>12)&1){}
 bool legal()const{return a!=p&&a!=b&&b!=p&&!(masks::king[a]&bit(b))&&(mover||!(masks::pawn[0][p]&bit(b)));}
 bool promotes(int q)const{
   if((masks::king[b]&bit(q))&&!(masks::king[a]&bit(q)))return false;
   for(int t:{Q,R}){
     const U64 fire=attacks(t,q,bit(q)|bit(a));
     if((fire&bit(b))||(masks::king[b]&~(masks::king[a]|bit(a)|fire|bit(q))))return true;
   }
   return false;
 }
 int solve()const{
   if(!mover){
     if(p+8!=a&&p+8!=b){
       if(rank(p)==6){if(promotes(p+8))return 1;}
       else if(distanceMap[state(a,b,p+8,1)]!=UNKNOWN)return 1;
       if(rank(p)==1&&p+16!=a&&p+16!=b&&distanceMap[state(a,b,p+16,1)]!=UNKNOWN)return 1;
     }
     int best=UNKNOWN;
     U64 moves=masks::king[a]&~(bit(b)|bit(p)|masks::king[b]);
     while(moves)best=std::min(best,1+distanceMap[state(pop(moves),b,p,1)]);
     return best;
   }
   U64 moves=masks::king[b]&~(bit(a)|masks::king[a]|masks::pawn[0][p]);
   if(!moves)return (masks::pawn[0][p]&bit(b))?0:UNKNOWN;
   if(moves&bit(p))return UNKNOWN;
   int worst=0;
   while(moves){
     int v=distanceMap[state(a,pop(moves),p,0)];
     if(v==UNKNOWN)return UNKNOWN;
     worst=std::max(worst,v+1);
   }
   return worst;
 }
};
int main(int argc,char**argv){
 masks::init();distanceMap.fill(UNKNOWN);
 int rounds=0;
 for(;;){
   int changed=0;
   for(int i=S-1;i>=0;i--){
     Diagram b(i);if(!b.legal())continue;
     int r=b.solve();
     if(r<distanceMap[i]){distanceMap[i]=U8(r);changed++;}
   }
   ++rounds;if(!changed)break;
 }
 int wins=0,count=0,longest=0;
 for(int i=0;i<S;i++){
    Diagram d(i);if(!d.legal())continue;
    count++;
    const U64 pawn=bit(d.p),a=bit(d.a),b=bit(d.b);
    if(distanceMap[i]!=UNKNOWN){wins++;longest=std::max(longest,int(distanceMap[i]));}
 }
 std::cout<<rounds<<" sweeps, "<<count<<" legal canonical positions, "<<wins<<" wins, longest DTZ "<<longest<<"\n";
 std::ofstream output("net/kpk.bin",std::ios::binary);
 output.write((char*)distanceMap.data(),distanceMap.size());return !output;
}
