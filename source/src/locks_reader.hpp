#pragma once
#include "locks.hpp"
#include "quartet_reader.hpp"
namespace nightjar::locks {
extern "C" const U8 nj_locks[],nj_locks_end[];
inline bool directoryOK(){
 return uintptr_t(nj_locks_end)-uintptr_t(nj_locks)==Bytes;
}
inline int value(const Board& b){
 return quartet::withClock(quartet::Result(nj_locks[address(b)]),b.half);
}
inline int score(const Board& b,int ply){
 const int z=value(b);
 if(z==quartet::Checkmated)return ply-Mate;
 // Deliberately smaller than the four-piece progress magnitude. These
 // distances are to a reset or mate and should not be announced as mate.
 return quartet::polarity(z)*(18500-quartet::distance(z)-ply);
}
inline Move pick(const Game& state,const std::vector<Move>& legal,int& out){
 const Board& b=state.pos;Move best{};int bestKey=-1000000;
 for(Move m:legal){
  Board v;Shift d;if(!b.play(m,v,d))continue;
  const int z=count(v.occ())==4?quartet::value(v):value(v);
  if(v.checked()&&!anyLegal(v)){out=Mate-1;return m;}
  const bool repeated=v.half>=8&&std::count(state.keys.begin(),state.keys.end(),v.hash)>=2;
  const int side=repeated?0:-quartet::polarity(z);
  const int distance=v.half?1+quartet::distance(z):1;
  int key=side*(50000-distance*100);
  if(side==0){
    int material=0;
    for(U64 s=v.occ()&~v.both(K);s;){
       const int p=v.sq[pop(s)];
       material+=(color(p)==b.stm?1:-1)*val[p];
    }
    key=material+(repeated?(material<0?1300:-300):0)+(v.insufficient()?25:0);
  }
  if(key>bestKey){bestKey=key;best=m;out=side*(18500-distance);}
 }
 return best;
}
}
