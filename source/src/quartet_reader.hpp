#pragma once
#include "quartet_packed.hpp"
namespace nightjar::quartet {
extern "C" const U8 nj_quartet[],nj_quartet_end[];
inline bool directoryOK(){
 const auto n=uintptr_t(nj_quartet_end)-uintptr_t(nj_quartet);
 return n>128&&fetch(nj_quartet,31)==0x34544a4e&&1u+fetch(nj_quartet,30)==n;
}
inline int value(const Board& pos){
 return withClock(includingEp(pos,unpack(nj_quartet,address(pos))),pos.half);
}
// With just two minor pieces and two kings a capture always draws.
// Consequently a forced win in this subspace can end only in checkmate.
// For other material, distance to the next reset need not be mate distance.
inline bool pureMinor(const Board& b){return !(b.both(P)|b.both(R)|b.both(Q));}
inline int score(const Board& pos,int ply){
 const int z=value(pos);
 if(z==Checkmated)return ply-Mate;
 return polarity(z)*((pureMinor(pos)?Mate:19500)-distance(z)-ply);
}
inline Move pick(const Game& history,const std::vector<Move>& legal,int& out){
 const Board& b=history.pos;
 int best=-999999;Move choice{};
 for(Move m:legal){
    Board v;Shift diff;
    if(!b.play(m,v,diff))continue;
    const int n=count(v.occ());
    // DTZ measures progress rather than distance to mate. For captures
    // or pawn pushes the current decision has distance one.
    const int z=n==3?three(v):value(v);
    const bool repeats=v.half>=8&&std::count(history.keys.begin(),history.keys.end(),v.hash)>=2;
    const int win=repeats?0:-polarity(z);
    if(v.checked()&&!anyLegal(v)){
       out=Mate-1;return m;
    }
    const int dtz=1+(v.half==0?0:distance(z));
    int key=win*(50000-100*dtz);
    if(!win){
       // Prefer a claimable ending when behind. If no capture is forced,
       // retain the higher-valued man. Never concede a legal draw.
       int material=0;
       for(U64 s=v.occ()&~v.both(K);s;){
         int p=v.sq[pop(s)];
         material+=(color(p)==b.stm?1:-1)*val[p];
       }
       key=material+(v.insufficient()?25:0)+(repeats?(material<0?1300:-300):0);
    }
    if(key>best){best=key;choice=m;out=win*((pureMinor(b)?Mate:19500)-dtz);}
 }
 return choice;
}
}
