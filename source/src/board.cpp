#include "board.hpp"
#include <charconv>
#include <cctype>
#include <stdexcept>
namespace nightjar{
namespace masks {
alignas(64) static U64 tables[107648];
void init(){
 static bool done=false;if(done)return;done=true;
 U64* next=tables;
 constexpr int dx[8]={0,1,0,-1,1,1,-1,-1},dy[8]={1,0,-1,0,1,-1,1,-1};
 for(int s=0;s<64;s++){
    for(int t=0;t<64;t++)if(t!=s){
      int a=file(t)-file(s),b=rank(t)-rank(s);
      if(std::max(abs(a),abs(b))==1)king[s]|=bit(t);
      if(abs(a*b)==2)knight[s]|=bit(t);
      if(abs(a)==1&&abs(b)==1)pawn[b<0][s]|=bit(t);
      if(!a||!b||abs(a)==abs(b)){
        int x=(a>0)-(a<0),y=(b>0)-(b<0);
        int u=s+8*y+x;
        while(u!=t){between[s][t]|=bit(u);u+=8*y+x;}
        for(int k=-7;k<=7;k++)if(unsigned(file(s)+x*k)<8&&unsigned(rank(s)+y*k)<8)
          line[s][t]|=bit(s+(x+8*y)*k);
      }
    }
    for(int kind=0;kind<2;kind++){
      auto walk=[&](U64 men,bool interior){
         U64 result=0;
         for(int dir=kind*4;dir<kind*4+4;dir++){
            int x=file(s),y=rank(s);
            while(unsigned(x+=dx[dir])<8&&unsigned(y+=dy[dir])<8){
              if(interior&&(unsigned(x+dx[dir])>=8||unsigned(y+dy[dir])>=8))break;
              U64 b=bit(y*8+x);result|=b;if(men&b)break;
            }
         }return result;
      };
      U64 mask=walk(0,true);
      (kind?bishop:rook)[s]={mask,next};
      U64 subset=0;
      do{*next++=walk(subset,false);subset=(subset-mask)&mask;}while(subset);
    }
 }
 assert(next==tables+107648);
 U64 seed=0x5128b6b4db73ad39ULL;
 for(auto& row:keys)for(U64& h:row)h=randomKey(seed);
 for(auto& row:castleKeys)for(U64& h:row)h=randomKey(seed);
 for(U64& h:epFile)h=randomKey(seed);turn=randomKey(seed);
}
}
bool Board::set(std::string_view fenstr){
 using namespace std;
 string cells,who,cast,target,hm="0",fm="1";
 istringstream in{string(fenstr)};
 if(!(in>>cells>>who>>cast>>target))return false;
 in>>hm>>fm;
 Board b{};memset(b.sq,NONE,sizeof b.sq);b.ep=64;
 int x=0,y=7;
 for(char c:cells){
    if(c=='/'){if(x!=8||--y<0)return false;x=0;}
    else if(c>='1'&&c<='8'){x+=c-'0';if(x>8)return false;}
    else{
      auto p=string_view(SYMBOL).find(c);
      if(p>=NONE||x>7)return false;
      b.place(int(p),y*8+x++);
    }
 }
 if(x!=8||y!=0||(who!="w"&&who!="b")||count(b.bb[K])!=1||count(b.bb[K+6])!=1||
    (b.both(P)&(RANK_1|RANK_8))||count(b.side[0])>16||count(b.side[1])>16)return false;
 b.stm=who=="b";
 if(b.stm)b.hash^=masks::turn;
 if(b.danger(b.ks[b.stm^1],b.occ(),b.stm))return false;
 for(char c:cast){
    if(c=='-')continue;
    int side=bool(islower((unsigned char)c)),home=56*side,king=b.ks[side];
    char sym=char(toupper((unsigned char)c));int sqR=-1;
    if(sym=='K'||sym=='Q'){
      bool ks=sym=='K';int f=ks?7:0;
      for(;f!=file(king);f+=ks?-1:1)
        if(b.sq[home+f]==makePC(side,R)){sqR=home+f;break;}
    }else if(sym>='A'&&sym<='H')sqR=home+sym-'A';
    else return false;
    if(sqR<0||b.sq[sqR]!=makePC(side,R)||rank(king)!=rank(home))return false;
    int i=side*2+(sqR<king);
    if(b.rights&(1<<i))return false;
    b.rights|=U8(1<<i);b.castleRook[i]=U8(sqR);
    b.hash^=masks::castleKeys[i][file(sqR)];
 }
 if(target!="-"){
    if(target.size()!=2||!coord(target[0],target[1]))return false;
    int t=posOf(target[0],target[1]);
    if(rank(relative(b.stm,t))!=5)return false;
    if(b.epPossible(t,b.stm)){b.ep=U8(t);b.hash^=masks::epFile[file(t)];}
 }
 auto read=[](const string& s,int& i){
    auto [p,e]=from_chars(s.data(),s.data()+s.size(),i);
    return p==s.data()+s.size()&&e==errc()&&i>=0;
 };
 int rule=0,move=1;
 if(!read(hm,rule)||!read(fm,move))return false;
 b.half=U16(min(rule,32000));b.full=U16(clamp(move,1,32000));
 b.checkers=b.attackers(b.ks[b.stm],b.occ(),b.stm^1);
 *this=b;return true;
}
std::string Board::fen(bool frc)const{
 std::string out;
 for(int y=7;y>=0;y--){
   int empty=0;
   for(int x=0;x<8;x++){
     int p=sq[8*y+x];
     if(p==NONE)empty++;else{if(empty)out+=char('0'+empty);empty=0;out+=SYMBOL[p];}
   }
   if(empty)out+=char('0'+empty);if(y)out+='/';
 }
 out+=stm?" b ":" w ";
 if(!rights)out+='-';
 for(int i=0;i<4;i++)if(rights&(1<<i))out+=frc?char("AAaa"[i]+file(castleRook[i])):"KQkq"[i];
 out+=" ";out+=ep==64?"-":square(ep);out+=' ';out+=std::to_string(half);out+=' ';out+=std::to_string(full);
 return out;
}
bool Board::canCastle(int i)const{
 if(!(rights&(1<<i))||checked()||stm!=i/2)return false;
 int a=ks[stm],b=castleRook[i],to=(stm*56)+(i&1?2:6),rt=(stm*56)+(i&1?3:5);
 U64 others=occ()^bit(a)^bit(b);
 if(others&(masks::between[a][to]|masks::between[b][rt]|bit(to)|bit(rt)))return false;
 U64 transit=masks::between[a][to];U64 open=occ()^bit(a);
 while(transit)if(danger(pop(transit),open,stm^1))return false;
 return !danger(to,others|bit(rt),stm^1);
}
bool Board::pseudo(Move m)const{
 int a=m.from(),b=m.to(),pc=sq[a],tag=m.flag();
 if(!m||pc>=NONE||color(pc)!=stm||a==b||tag>PROMOTE_Q)return false;
 if(m.castle()){
   int i=stm*2+(b<a);
   return type(pc)==K&&b==castleRook[i]&&canCastle(i);
 }
 if((side[stm]|both(K))&bit(b))return false;
 if(type(pc)!=P)return tag==NORMAL&&(attacks(pc,a,occ())&bit(b));
 if(m.ep())return b==ep&&(masks::pawn[stm][a]&bit(b));
 if((rank(relative(stm,b))==7)!=m.promo())return false;
 if(sq[b]!=NONE)return masks::pawn[stm][a]&bit(b);
 return b==a+stride(stm)||(rank(relative(stm,a))==1&&b==a+2*stride(stm)&&sq[a+stride(stm)]==NONE);
}
template<bool Caps,bool Quiets>void Board::generate(Moves& out) const{
 U64 us=side[stm],them=side[stm^1],occupied=us|them,targets=(Caps?them:0)|(Quiets?~occupied:0);
 int king=ks[stm];
 auto push=[&](int from,U64 dst){while(dst)out.add(from,pop(dst));};
 push(king,masks::king[king]&targets);
 if(many(checkers))return;
 U64 evade=checkers?(checkers|masks::between[king][first(checkers)]):~U64(0);
 targets&=evade;
 int fwd=stride(stm);U64 p=pcs(stm,P);
 auto pawns=[&](U64 to,int step){
   U64 promotions=to&(RANK_1|RANK_8);
   if constexpr(Caps)while(promotions){int t=pop(promotions);out.add(t-step,t,PROMOTE_Q);out.add(t-step,t,PROMOTE_N);out.add(t-step,t,PROMOTE_R);out.add(t-step,t,PROMOTE_B);}
   to&=~(RANK_1|RANK_8);
   while(to){int t=pop(to);out.add(t-step,t);}
 };
 if constexpr(Caps){
   U64 left=stm?(p&~FILE_A)>>9:(p&~FILE_A)<<7;
   U64 right=stm?(p&~FILE_H)>>7:(p&~FILE_H)<<9;
   pawns(left&them&evade,fwd-1);pawns(right&them&evade,fwd+1);
   if(ep!=64){U64 src=masks::pawn[stm^1][ep]&p;while(src)out.add(pop(src),ep,EP);}
 }
 U64 one=(stm?p>>8:p<<8)&~occupied;
 if constexpr(Quiets){
   U64 twice=(stm?one>>8:one<<8)&~occupied&(RANK_1<<(stm?32:24));
   pawns(twice&evade,2*fwd);
   pawns(one&evade,fwd);
 }else if constexpr(Caps)pawns(one&evade&(RANK_1|RANK_8),fwd);
 if constexpr(Quiets)if(rights&&!checkers){
   for(int i=stm*2;i<stm*2+2;i++)if(canCastle(i))out.add(king,castleRook[i],CASTLE);
 }
 U64 ns=pcs(stm,N);
 while(ns){int s=pop(ns);push(s,masks::knight[s]&targets);}
 U64 bs=diag(stm);
 while(bs){int s=pop(bs);push(s,bishopMoves(s,occupied)&targets);}
 U64 rs=orth(stm);
 while(rs){int s=pop(rs);push(s,rookMoves(s,occupied)&targets);}
}
template void Board::generate<true,true>(Moves&)const;
template void Board::generate<true,false>(Moves&)const;
template void Board::generate<false,true>(Moves&)const;
Move Board::parse(std::string_view text,bool frc)const{
 Moves list;all(list);Board b;Shift d;
 for(Move m:list)if(m.text(frc)==text&&play(m,b,d))return m;
 if(!frc)for(Move m:list)if(m.castle()&&m.text(true)==text&&play(m,b,d))return m;
 return {};
}
bool Board::tacticalCheck(Move m)const{
 const int target=ks[stm^1],dst=m.dst();
 const int pc=m.promo()?makePC(stm,m.promoted()):sq[m.from()];
 const U64 vacant=occ()^bit(m.from());
 return attacks(pc,dst,vacant)&bit(target);
}
bool Board::see(Move m,int threshold)const{
 if(m.castle())return threshold<=0;
 int a=m.from(),b=m.to(),pc=sq[a],att=m.promo()?makePC(stm,m.promoted()):pc;
 int equity=captureValue(m)-threshold;
 if(equity<0)return false;
 equity=val[att]-equity;
 if(equity<=0)return true;
 U64 occupied=occ()&~(bit(a)|bit(b));
 if(m.ep())occupied&=~bit(b^8);
 U64 atk=allAttackers(b,occupied);
 U64 bh=both(B)|both(Q),rv=both(R)|both(Q);
 int c=stm^1;bool passes=true;
 while(true){
   U64 own=atk&side[c]&occupied;
   if(!own)break;
   int t=0;while(!(own&pcs(c,t)))++t;
   int from=first(own&pcs(c,t));
   occupied^=bit(from);
   passes=!passes;
   if(t==K){if(atk&side[c^1]&occupied)passes=!passes;break;}
   equity=val[t]-equity;
   if(equity<int(passes))break;
   if(t==P||t==B||t==Q)atk|=bishopMoves(b,occupied)&bh;
   if(t==R||t==Q)atk|=rookMoves(b,occupied)&rv;
   c^=1;
 }
 return passes;
}
bool anyLegal(const Board& b){
 Moves list;b.all(list);Board to;Shift d;
 for(Move m:list)if(b.play(m,to,d))return true;return false;
}
U64 perft(const Board& b,int depth){
 if(depth<=0)return 1;
 Moves list;b.all(list);Board to;Shift d;U64 total=0;
 for(Move m:list)if(b.play(m,to,d))total+=depth==1?1:perft(to,depth-1);
 return total;
}
}

