#pragma once
// Five men, two opposing pawns blocked face to face, one extra non-pawn.
// Turn the owner of the extra man towards rank eight, then reflect files.
// The two pawns have no noncapture move. Every irreversible transition is
// a capture into a four-piece ending, including a capture-promotion.
#include "quartet_packed.hpp"
namespace nightjar::locks {
constexpr int Slice=1<<19, Groups=4*5*4, Bytes=Groups*Slice;
inline bool applies(const Board& b){
 const U64 a=b.pcs(WHITE,P),d=b.pcs(BLACK,P);
 return !b.rights && b.ep>=64 && a && !many(a) && (a<<8)==d && count(b.occ())==5;
}
inline int address(const Board& b){
 int man=first(b.occ()&~(b.both(K)|b.both(P)));
 const int side=color(b.sq[man]);
 int p=relative(side,first(b.pcs(side,P))),mask=side*56;
 if(file(p)>=4){mask^=7;p^=7;}
 const int group=(type(b.sq[man])-1)*20+(rank(p)-1)*4+file(p);
 return group*Slice+(b.ks[side]^mask)+((b.ks[side^1]^mask)<<6)+((man^mask)<<12)+((b.stm^side)<<18);
}
}

