#pragma once
// Nightjar's four-piece solver and reader share this coordinate system.
// A position with no castling rights is oriented toward its first extra
// piece. When there are pawns that piece is a White pawn on files a-d.
// With no pawns we fold the first king into ten squares. All other pieces
// are transformed by the same automorphism of the board.
#include "search.hpp"
#include "endings.hpp"
namespace nightjar::quartet {
using Result=std::int8_t;
constexpr int Checkmated=-127;
struct Code{int kind,index;};
inline int family(int a,int b,bool split){return int(split)*15+b*(b+1)/2+a;}
struct Class{
 int kind,a,b;bool split;
 Class(int k):kind(k),a(k%15),b(0),split(k>=15){while(a>b){a-=++b;}}
 int pawns()const{return int(a==P)+int(b==P);}
 int groups()const{return pawns()==0?1:pawns()==1?6:36;}
 int fringe()const{return pawns()==0?20<<18:pawns()==1?2<<20:2<<17;}
 int size()const{return groups()*fringe();}
 int other()const{return b+6*int(split);}
};
inline int transpose(int s){return file(s)*8+rank(s);}
inline Code address(const Board& pos){
 U64 men=pos.occ()&~pos.both(K);int p=pop(men),q=first(men);
 int x=pos.sq[p],y=pos.sq[q];
 if(type(x)>type(y)||(type(x)==type(y)&&color(x)>color(y))){std::swap(p,q);std::swap(x,y);}
 const int side=color(x),turn=pos.stm^side;bool split=side!=color(y);
 int a=type(x),b=type(y),kind=family(a,b,split);
 int wk=relative(side,pos.ks[side]),bk=relative(side,pos.ks[side^1]);
 p=relative(side,p);q=relative(side,q);
 if(a==P){
   const auto tie=[](int s){return 8*std::min(file(s),7-file(s))+file(s);};
   if(!split&&b==P&&(rank(p)<rank(q)||(rank(p)==rank(q)&&tie(p)>tie(q))))std::swap(p,q);
   int h=file(p)>=4?7:0;
   wk^=h;bk^=h;p^=h;q^=h;
   int r=6-rank(p),mini=bk+64*wk+4096*file(p);
   if(b==P){
     int s=split?rank(q)-1:6-rank(q);
     return {kind,mini+(file(q)<<14)+(turn<<17)+((6*r+s)<<18)};
   }
   return {kind,mini+(q<<14)+(turn<<20)+(r<<21)};
 }
 int mask=(file(wk)>=4?7:0)^(rank(wk)>=4?56:0);
 wk^=mask;bk^=mask;p^=mask;q^=mask;
 if(file(wk)>rank(wk)){
    wk=transpose(wk);bk=transpose(bk);p=transpose(p);q=transpose(q);
 }
 if(!split&&a==b&&p>q)std::swap(p,q);
 int tri=rank(wk)*(rank(wk)+1)/2+file(wk);
 return {kind,bk+(q<<6)+(p<<12)+((turn*10+tri)<<18)};
}
inline int polarity(int n){return int(n>0)-int(n<0);}
inline int three(const Board& b){
 if(count(b.occ())<3||b.insufficient())return 0;
 return polarity(exactThree(b,0));
}
inline int distance(int v){return v==Checkmated?0:std::abs(v);}
inline int withClock(int raw,int half){
 if(raw==Checkmated)return Checkmated;
 return std::abs(raw)+half>100?0:raw;
}
// An en passant reply appears only after a double push. Compare against
// all ordinary replies. A legal ep capture can be the only legal move.
inline int includingEp(const Board& b,int value){
 if(b.ep>=64)return value;
 U64 from=masks::pawn[b.stm^1][b.ep]&b.pcs(b.stm,P);
 bool found=false;int best=-2;
 while(from){
   Board next;Shift d;Move m(pop(from),b.ep,EP);
   if(b.play(m,next,d)){found=true;best=std::max(best,-three(next));}
 }
 if(!found)return value;
 if(best>0)return 1;
 if(value>0)return value;
 if(best==0)return 0;
 if(value<0&&value!=Checkmated)return value;
 Board plain=b;plain.ep=64;
 return anyLegal(plain)?0:-1;
}
}
