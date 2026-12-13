#pragma once
#include "board.hpp"
namespace nightjar {
extern "C" const U8 nj_pawn_ending[],nj_major_ending[];
// When there are three pieces, orient the attacker to White. The clock
// distance in a pawn position ends at the next winning push, not at mate.
inline int exactThree(const Board& b,int ply){
 if(count(b.occ())!=3)return Unseen;
 int sq=first(b.occ()&~b.both(K)),pc=b.sq[sq],p=type(pc),a=color(pc),turn=b.stm^a;
 int wk=b.ks[a],bk=b.ks[a^1];
 if(p==B||p==N)return 0;
 if(p==P){
    int flip=(a*56)^(file(sq)>=4?7:0);
    wk^=flip;bk^=flip;sq^=flip;
    int index=wk+(bk<<6)+(turn<<12)+(((rank(sq)-1)*4+file(sq))<<13);
    int dtz=nj_pawn_ending[index];
    if(dtz==255||dtz+b.half>100)return 0;
    if(!dtz)return turn?ply-Mate:Mate-ply;
    int v=20500+rank(sq)*48-dtz;
    return turn?-v:v;
 }
 int index=wk+(bk<<6)+(sq<<12)+(turn<<18)+(int(p==Q)<<19);
 int dist=nj_major_ending[index];
 if(dist==255||dist+b.half>100)return 0;
 int v=Mate-ply-dist;return turn?-v:v;
}
}

