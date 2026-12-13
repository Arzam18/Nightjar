#include "cycle.hpp"
#include <iostream>
#include <random>
using namespace nightjar;
bool reproduced(const Board& a,const Board& b){
 return a.stm==b.stm&&a.rights==b.rights&&a.ep==b.ep&&!memcmp(a.bb,b.bb,sizeof a.bb);
}
int main(){
 masks::init();std::mt19937 rand(21096721);int tests=0,hits=0,shortened=0,checks=0;
 Board pos[128];
 for(int g=0;g<1700;g++){
   if(!pos[0].set(START))return 1;
   for(int ply=0;ply<119;ply++){
     Board& b=pos[ply];Moves possible;b.all(possible);
     int prev=rand()%5==0?rand()%(ply+1):ply;
     if(prev!=ply)++shortened;
     Move actual=closingCycle(pos,ply,prev);
     bool answer=false,correct=false;
     int maxScore=-1;Move best{};
     for(Move m:possible){
       Board next;Shift change;
       if(!b.play(m,next,change))continue;
       int priority=int(rand()%1000);
       if(g%2&&!b.noisy(m)&&type(b.sq[m.from()])!=P)priority+=160;
       bool cycles=false;
       for(int j=ply-3;j>=ply-prev;j-=2)
          if(reproduced(next,pos[j]))cycles=true;
       if(cycles){
          if(g%3==0)priority+=1250;
          answer=true;if(actual==m)correct=true;
       }
       if(priority>maxScore){best=m;maxScore=priority;pos[ply+1]=next;}
     }
     ++tests;
     if(bool(actual)!=answer||(!correct&&answer)){std::cerr<<b.fen()<<" plies "<<prev<<" discrepancy"<<std::endl;return 2;}
     hits+=answer;checks+=answer&&b.checked();
     if(!best)break;
   }
 }
 std::cout<<"positions "<<tests<<", closing replies "<<hits<<", when checked "<<checks<<", restricted history "<<shortened<<std::endl;
 return hits>5000&&tests>150000?0:3;
}
