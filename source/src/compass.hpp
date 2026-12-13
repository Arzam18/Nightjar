#pragma once
// Nightjar: a small policy over the non-capturing moves. The features used in
// the softmax fit and the search are deliberately the same. All input comes
// from the current board. No opening or other game database at runtime.
// Included in the nightjar namespace just below Threats.
namespace compass {
 constexpr int PathN=6*32*64, From=PathN, To=From+4*6*64;
 constexpr int Safety=To+4*6*64, Reach=Safety+4*6*100;
 constexpr int Home=Reach+6*10*32, Hunt=Home+4*6*64;
 constexpr int Space=Hunt+4*6*64, Band=Space+4*6*32;
 constexpr int Count=Band+4*6*16;
 static_assert(Count<65536);
 using Pattern=std::array<U16,9>;
 struct Map {
   U64 defended=0,twice=0,ownPawns=0;
   int material=0;
   // Lower material bands cover late endings. A destination gets credit for
   // friendly support only once the mover itself is excluded.
   inline void make(const Board& b){
      const U64 occ=b.occ();
      material=std::min(3,(count(occ)-2)/8);
      for(U64 group=b.side[b.stm];group;){
        const int s=pop(group);
        const U64 cover=attacks(b.sq[s],s,occ);
        twice|=defended&cover;defended|=cover;
      }
      ownPawns=pawnsAttack(b.stm,b.pcs(b.stm,P));
   }
   static inline int range(int x,int y){
      return std::max(std::abs(file(x)-file(y)),std::abs(rank(x)-rank(y)));
   }
   static inline int danger(int square,const Threats& t){
      return int((t.all>>square)&1)+int((t.rook>>square)&1)+int((t.minor>>square)&1)+int((t.pawn>>square)&1);
   }
   inline Pattern pattern(const Board& b,Move m,const Threats& them)const{
      const int us=b.stm,foe=us^1;
      const int a=m.from(),z=m.dst(),p=type(b.sq[a]),pt=material*6+p;
      const int flip=us*56+(file(a)>=4?7:0),x=a^flip,y=z^flip;
      const int folded=rank(x)*4+file(x);
      const int startRisk=2*danger(a,them)+int((defended>>a)&1);
      const U64 support=(p==P||m.castle())?defended:twice;
      const int landing=2*danger(z,them)+int((support>>z)&1);
      const U64 newHits=attacks(b.sq[a],z,b.occ()^bit(a));
      const U64 victims=newHits&b.side[foe];
      const int attack=int(bool(victims&b.pcs(foe,K)))*16+int(bool(victims&b.pcs(foe,Q)))*8+
        int(bool(victims&b.pcs(foe,R)))*4+int(bool(victims&(b.pcs(foe,N)|b.pcs(foe,B))))*2+int(bool(victims&b.pcs(foe,P)));
      const int home=range(a,b.ks[us])*8+range(z,b.ks[us]);
      const int hunt=range(a,b.ks[foe])*8+range(z,b.ks[foe]);
      const int freedom=count(newHits&~(b.side[us]|them.pawn));
      const int flags=8*int(m.castle())+4*int((ownPawns>>z)&1)+2*int((them.all>>z)&1)+int(bool(newHits&b.side[us]&~bit(a)));
      return {U16((p*32+folded)*64+y),U16(From+pt*64+x),U16(To+pt*64+y),
           U16(Safety+pt*100+startRisk*10+landing),U16(Reach+(p*10+landing)*32+attack),
           U16(Home+pt*64+home),U16(Hunt+pt*64+hunt),U16(Space+32*pt+freedom),
           U16(Band+16*pt+flags)};
   }
 };
#ifdef NJ_COMPASS
 #include "compass_fit.hpp"
 inline int score(const Map& context,const Board& b,Move m,const Threats& them){
   const auto slots=context.pattern(b,m,them);
   int out=0;
   for(auto index:slots)out+=points[index];
   return std::clamp(out,-6800,6800);
 }
#endif
}
