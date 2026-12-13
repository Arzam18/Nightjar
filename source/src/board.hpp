// Nightjar — bitboards, state transitions, and move representation.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
namespace nightjar {
using U64=std::uint64_t;
using U32=std::uint32_t;
using U16=std::uint16_t;
using U8=std::uint8_t;
using I16=std::int16_t;
constexpr int WHITE=0, BLACK=1, P=0,N=1,B=2,R=3,Q=4,K=5,NONE=12;
constexpr int MAX_MOVES=256, HEIGHT=128, PAD=8;
constexpr U64 FILE_A=0x0101010101010101ULL, FILE_H=FILE_A<<7;
constexpr U64 RANK_1=255, RANK_8=255ULL<<56;
constexpr U64 DARK_SQUARES=0xAA55AA55AA55AA55ULL;
constexpr int val[]={100,312,330,520,985,22000,100,312,330,520,985,22000,0};
constexpr char SYMBOL[]="PNBRQKpnbrqk.";
constexpr std::string_view START="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
inline int rank(int s){return s>>3;}
inline int file(int s){return s&7;}
inline int color(int p){return p>=6;}
inline int type(int p){return p%6;}
inline int makePC(int c,int t){return c*6+t;}
inline U64 bit(int s){return U64(1)<<s;}
inline int first(U64 x){return std::countr_zero(x);}
inline int pop(U64& x){int i=first(x);x&=x-1;return i;}
inline int count(U64 x){return std::popcount(x);}
inline bool many(U64 x){return (x&(x-1))!=0;}
inline U64 pawnsAttack(int c,U64 b){return c?((b&~FILE_H)>>7)|((b&~FILE_A)>>9):((b&~FILE_A)<<7)|((b&~FILE_H)<<9);}
inline int stride(int c){return c?-8:8;}
inline int relative(int c,int s){return s^(56*c);}
inline int posOf(char f,char r){return (f-'a')+8*(r-'1');}
inline bool coord(char f,char r){return f>='a'&&f<='h'&&r>='1'&&r<='8';}
inline std::string square(int s){return std::string{char('a'+file(s)),char('1'+rank(s))};}
inline U64 randomKey(U64& s){
 s+=0x9e3779b97f4a7c15ULL;U64 r=s;
 r=(r^(r>>30))*0xbf58476d1ce4e5b9ULL;
 r=(r^(r>>27))*0x94d049bb133111ebULL;
 return r^(r>>31);
}
enum Tag { NORMAL,CASTLE,EP,PROMOTE_N,PROMOTE_B,PROMOTE_R,PROMOTE_Q };
struct Move {
 // Value initialization gives the null move. Scratch arrays only fill used entries.
 U16 x;
 constexpr Move()=default;
 explicit constexpr Move(U16 v):x(v){}
 constexpr Move(int a,int b,int f=0):x(U16(a|(b<<6)|(f<<12))){}
 int from() const{return x&63;}
 int to() const{return (x>>6)&63;}
 int flag() const{return x>>12;}
 bool castle()const{return flag()==CASTLE;}
 bool ep()const{return flag()==EP;}
 bool promo()const{return flag()>=PROMOTE_N;}
 int promoted()const{return flag()-PROMOTE_N+N;}
 int dst()const{return castle()?(from()&56)+(to()>from()?6:2):to();}
 int rookDest()const{return (from()&56)+(to()>from()?5:3);}
 int index()const{return x&4095;}
 explicit operator bool()const{return x!=0;}
 bool operator==(const Move& other)const=default;
 std::string text(bool frc=false)const{
   if(!x)return "0000";
   std::string s=square(from())+square(frc?to():dst());
   if(promo())s+=SYMBOL[promoted()+6];return s;
 }
};
struct Moves {
 Move moves[MAX_MOVES];
 int size=0;
 void add(Move m){if(size<MAX_MOVES)moves[size++]=m;}
 void add(int a,int b,int tag=0){add(Move(a,b,tag));}
 Move* begin(){return moves;}
 Move* end(){return moves+size;}
};
struct Shift {
 // A move takes off one or two pieces and puts one or two back.
 int remove[2],add[2];int nr,na;
 void clear(){nr=na=0;}
};
struct Ray {U64 mask;const U64* attacks;};
namespace masks{
 inline U64 knight[64],king[64],pawn[2][64],between[64][64],line[64][64];
 inline Ray rook[64],bishop[64];
 inline U64 keys[12][64],castleKeys[4][8],epFile[8],turn;
 void init();
}
inline U64 slide(const Ray& a,U64 occ){
 #if defined(__BMI2__)
 return a.attacks[_pext_u64(occ,a.mask)];
 #else
 unsigned key=0,n=0;U64 m=a.mask;while(m){key|=((occ>>pop(m))&1)<<n++;}return a.attacks[key];
 #endif
}
inline U64 rookMoves(int sq,U64 occ){return slide(masks::rook[sq],occ);}
inline U64 bishopMoves(int sq,U64 occ){return slide(masks::bishop[sq],occ);}
inline U64 attacks(int pc,int sq,U64 occ){
 switch(type(pc)){
   case P:return masks::pawn[color(pc)][sq];
   case N:return masks::knight[sq];
   case B:return bishopMoves(sq,occ);
   case R:return rookMoves(sq,occ);
   case Q:return bishopMoves(sq,occ)|rookMoves(sq,occ);
   default:return masks::king[sq];
 }
}
struct Board {
 U64 bb[12],side[2];
 U64 hash,pawnKey,nonPawn[2],lightKey,heavyKey;
 U64 checkers;
 U8 sq[64];
 U8 stm,ks[2],ep,rights,castleRook[4];
 U16 half,full;
 U64 occ()const{return side[0]|side[1];}
 U64 both(int t)const{return bb[t]|bb[t+6];}
 U64 pcs(int c,int t)const{return bb[makePC(c,t)];}
 U64 sliders()const{return both(B)|both(R)|both(Q);}
 U64 pieces(int c)const{return side[c]&~(pcs(c,P)|pcs(c,K));}
 U64 diag(int c)const{return pcs(c,B)|pcs(c,Q);}
 U64 orth(int c)const{return pcs(c,R)|pcs(c,Q);}
 bool checked()const{return checkers!=0;}
 bool noisy(Move m)const{return m.promo()||m.ep()||(!m.castle()&&sq[m.to()]!=NONE);}
 int victim(Move m)const{return m.ep()?P:((sq[m.to()]==NONE||m.castle())?6:type(sq[m.to()]));}
 int captureValue(Move m)const{return (m.ep()?val[P]:m.castle()?0:val[sq[m.to()]])+(m.promo()?val[m.promoted()]-val[P]:0);}
 int phase()const{return count(both(N)|both(B))+2*count(both(R))+4*count(both(Q));}
 bool insufficient()const{
  if(both(P)|both(R)|both(Q))return false;
  U64 ns=both(N),bs=both(B);
  return !many(ns|bs)||(!ns&&(!(bs&DARK_SQUARES)||!(bs&~DARK_SQUARES)));
 }
 U64 attackers(int s,U64 occMask,int c)const{
   using namespace masks;
   return occMask&((pcs(c,N)&knight[s])|(pcs(c,P)&pawn[c^1][s])|(pcs(c,K)&king[s])|
      (diag(c)&bishopMoves(s,occMask))|(orth(c)&rookMoves(s,occMask)));
 }
 bool danger(int s,U64 occupied,int c)const{
   using namespace masks;
   if(occupied&((pcs(c,N)&knight[s])|(pcs(c,P)&pawn[c^1][s])|(pcs(c,K)&king[s])))return true;
   if(occupied&diag(c)&bishopMoves(s,occupied))return true;
   return (occupied&orth(c)&rookMoves(s,occupied))!=0;
 }
 U64 allAttackers(int s,U64 o)const{
   using namespace masks;
   U64 q=both(Q);
   return o&((both(N)&knight[s])|(bb[P]&pawn[1][s])|(bb[P+6]&pawn[0][s])|(both(K)&king[s])|
     ((both(B)|q)&bishopMoves(s,o))|((both(R)|q)&rookMoves(s,o)));
 }
 U64 pinned(int c)const{
   const int s=ks[c];U64 o=occ(),p=0;
   U64 candidates=(bishopMoves(s,0)&diag(c^1))|(rookMoves(s,0)&orth(c^1));
   while(candidates){U64 m=masks::between[s][pop(candidates)]&o;if(!many(m))p|=m;}
   return p&side[c];
 }
 void toggle(int p,int s){
    const int c=color(p);const U64 b=bit(s),h=masks::keys[p][s];
    side[c]^=b;bb[p]^=b;hash^=h;
    if(type(p)==P)pawnKey^=h;
    else{nonPawn[c]^=h;
      if(type(p)==B||type(p)==N||type(p)==K)lightKey^=h;
      if(type(p)==Q||type(p)==R||type(p)==K)heavyKey^=h;
    }
 }
 void place(int p,int s){sq[s]=U8(p);toggle(p,s);if(type(p)==K)ks[color(p)]=U8(s);}
 void erase(int p,int s){sq[s]=NONE;toggle(p,s);}
 void lose(int bitNo){
   rights^=U8(1<<bitNo);hash^=masks::castleKeys[bitNo][file(castleRook[bitNo])];
 }
 bool epPossible(int target,int c)const{
   int captured=target^8;
   if(sq[target]!=NONE||sq[captured]!=makePC(c^1,P))return false;
   U64 tryPawns=masks::pawn[c^1][target]&pcs(c,P);
   while(tryPawns)if(!danger(ks[c],occ()^bit(captured)^bit(pop(tryPawns))^bit(target),c^1))return true;
   return false;
 }
 bool canCastle(int i)const;
 bool set(std::string_view fen);
 std::string fen(bool frc=false)const;
 bool pseudo(Move m)const;
 bool see(Move m,int threshold=0)const;
 bool tacticalCheck(Move m)const;
 Move parse(std::string_view s,bool frc=false)const;
 template<bool Captures,bool Quiet>void generate(Moves&)const;
 void all(Moves& m)const{generate<true,true>(m);}
 bool play(Move m,Board& next,Shift& diff)const;
 void pass(Board& next)const;
};
inline void Board::pass(Board& to)const{
 to=*this;to.stm^=1;to.hash^=masks::turn;to.checkers=0;
 if(ep<64){to.hash^=masks::epFile[file(ep)];to.ep=64;}
}
inline bool Board::play(Move m,Board& v,Shift& d) const{
 const int a=m.from(),b=m.to(),pc=sq[a],dest=m.dst(),enemy=stm^1;
 assert(pc<12&&color(pc)==stm);
 v=*this;v.hash^=masks::turn;v.stm=U8(enemy);v.half++;v.full+=stm;
 if(ep<64){v.hash^=masks::epFile[file(ep)];v.ep=64;}
 d.nr=d.na=1;v.erase(pc,a);d.remove[0]=pc*64+a;
 if(m.castle()){
    const int rook=makePC(stm,R),end=m.rookDest();
    v.erase(rook,b);v.place(rook,end);
    d.remove[d.nr++]=rook*64+b;d.add[d.na++]=rook*64+end;
 }else{
    const int hit=m.ep()?b^8:b;
    int lost=sq[hit];
    if(lost!=NONE){
       assert(color(lost)==enemy&&type(lost)!=K);
       v.erase(lost,hit);d.remove[d.nr++]=lost*64+hit;v.half=0;
    }
 }
 const int arriving=m.promo()?makePC(stm,m.promoted()):pc;
 v.place(arriving,dest);d.add[0]=arriving*64+dest;
 if(v.danger(v.ks[stm],v.occ(),enemy))return false;
 if(type(pc)==P){
   v.half=0;
   if((a^b)==16&&(masks::pawn[stm][(a+b)/2]&pcs(enemy,P))&&v.epPossible((a+b)/2,enemy)){
     v.ep=U8((a+b)/2);v.hash^=masks::epFile[file(a)];
   }
 }
 if(rights){
   if(type(pc)==K){
     if(rights&(1<<(stm*2)))v.lose(stm*2);
     if(rights&(1<<(stm*2+1)))v.lose(stm*2+1);
   }
   if(type(pc)==R||(!m.castle()&&sq[b]!=NONE&&type(sq[b])==R)){
     unsigned bits=v.rights;
     while(bits){int n=std::countr_zero(bits);bits&=bits-1;
       if(a==castleRook[n]||b==castleRook[n])v.lose(n);
     }
   }
 }
 v.checkers=v.attackers(v.ks[enemy],v.occ(),stm);
 return true;
}
U64 perft(const Board&,int);
bool anyLegal(const Board&);
}

