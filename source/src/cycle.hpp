#pragma once
#include "board.hpp"
namespace nightjar {
// Would one legal, reversible move reproduce an ancestor on the current line?
// This accelerates a draw score already returned by claims() in the child.
// It does not make a twofold repetition a legal claim at the game root.
// For each odd time-distance, compare both occupancy sets. A valid candidate
// must swap exactly one bit of our army without moving an opposing piece.
// Confirm rights, move legality, en passant and every piece board before use.
inline Move closingCycle(const Board* line,int ply,int sincePass){
 const Board& b=line[ply];const int c=b.stm;
 int limit=std::min({ply,int(b.half),sincePass});
 for(int i=3;i<=limit;i+=2){
   const Board& before=line[ply-i];
   if(before.nonPawn[c^1]!=b.nonPawn[c^1])continue;
   if(before.rights!=b.rights)break;
   U64 lost=b.side[c]&~before.side[c],gained=before.side[c]&~b.side[c];
   if(count(lost)!=1||count(gained)!=1||before.ep!=64)continue;
   const int a=first(lost),z=first(gained);
   if(b.sq[a]!=before.sq[z]||type(b.sq[a])==P)continue;
   Move m(a,z);if(!b.pseudo(m))continue;
   Board child;Shift diff;
   if(b.play(m,child,diff)&&child.hash==before.hash&&child.stm==before.stm&&child.rights==before.rights&&
       child.ep==before.ep&&memcmp(child.bb,before.bb,sizeof before.bb)==0)return m;
 }
 return {};
}
}
