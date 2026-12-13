#pragma once
#include "search.hpp"
namespace nightjar {
constexpr int Kinds=768, Blank=768;
inline int moveKey(const Board& b,Move m){return b.sq[m.from()]*64+m.dst();}
inline int maskId(U64 key){return int(key&16383);}
struct Info{
 // Description of the previous move, followed by this position's report.
 Move prior{}; int last=Blank,sincePass=0,extension=0,stat=0;
 bool captured=false,wasCheck=false;
 int eval=Unseen,raw=Unseen,cutoffs=0,ordinal=0;
 void arrive(Move m,int key,bool cap,int history,int plies,int ext){
   prior=m;last=key;captured=cap;stat=history;sincePass=plies;extension=ext;
 }
};
struct Threats{
 U64 pawn,minor,rook,all;
 void build(const Board& b,int c){
   U64 o=b.occ();
   pawn=pawnsAttack(c,b.pcs(c,P));minor=pawn;
   for(U64 s=b.pcs(c,N);s;)minor|=masks::knight[pop(s)];
   for(U64 s=b.pcs(c,B);s;)minor|=bishopMoves(pop(s),o);
   rook=minor;for(U64 s=b.pcs(c,R);s;)rook|=rookMoves(pop(s),o);
   all=rook|masks::king[b.ks[c]];
   for(U64 s=b.pcs(c,Q);s;){int p=pop(s);all|=bishopMoves(p,o)|rookMoves(p,o);}
 }
 int index(Move m)const{
   return int((all>>m.from())&1)*2+int((all>>m.dst())&1);
 }
 int incentive(int t,Move m)const{
   U64 risk=t==N||t==B?pawn:t==R?minor:t==Q?rook:0;
   int stakes=t==Q?3550:t==R?2950:2120;
   if(bit(m.dst())&risk)return -stakes;
   return bit(m.from())&risk?stakes:0;
 }
};
#include "compass.hpp"
// A cheap hint for a safe new attack on a more valuable piece. Ordering
// uses only the geometry. The pruning exception asks SEE separately.
inline int raisesThreat(const Board& b,Move m){
 if(m.castle())return 0;
 const int pc=b.sq[m.from()],t=type(pc),e=b.stm^1;
 if(t>=Q)return 0;
 U64 major=b.pcs(e,Q);
 if(t<R)major|=b.pcs(e,R);
 if(t==P)major|=b.pcs(e,N)|b.pcs(e,B);
 if(!major)return 0;
 U64 attacked=attacks(pc,m.dst(),b.occ()^bit(m.from()))&major;
 if(!attacked)return 0;
 U64 fresh=attacked&~attacks(pc,m.from(),b.occ());
 if(!fresh)return 0;
 return many(attacked)?3:(attacked&b.pcs(e,Q))?2:1;
}
struct History {
 I16 quiet[2][4][4096];
 I16 capture[Kinds][7];
 I16 follow[2][Kinds+1][Kinds];
 I16 pawn[512][Kinds];
 I16 staticDelta[Kinds];
 I16 trust[2];
 I16 adjust[2][5][16384];
 I16 link[Kinds][Kinds];
 Move counter[Kinds+1],killer[HEIGHT+8];
 static void update(I16& h,int n,int cap=16384){
    n=std::clamp(n,-cap,cap);
    h=I16(int(h)+n-int(h)*std::abs(n)/cap);
 }
 void clear(){std::memset(this,0,sizeof *this);}
 void soften(){
    for(auto& s:quiet)for(auto& t:s)for(auto& h:t)h=I16(h*7/8);
    for(auto& row:pawn)for(auto& h:row)h=I16(h*7/8);
    for(auto& m:killer)m={};
 }
 int qScore(const Board& b,const Info* ss,const Threats& atk,Move m,int key)const{
   return 2*quiet[b.stm][atk.index(m)][m.index()]+
      2*follow[ss->captured][ss[0].last][key]+
      follow[ss[-1].captured][ss[-1].last][key]+
      follow[ss[-3].captured][ss[-3].last][key]+
      follow[ss[-5].captured][ss[-5].last][key]/2+
      pawn[b.pawnKey&511][key]+staticDelta[key];
 }
 void reinforce(const Board& b,Info* ss,const Threats& atk,Move m,int bonus){
   int key=moveKey(b,m);
   update(quiet[b.stm][atk.index(m)][m.index()],bonus);
   update(pawn[b.pawnKey&511][key],bonus*3/4);
   constexpr int lag[]={0,1,3,5},fraction[]={16,12,8,5};
   for(int i=0;i<4;i++){
     auto& prev=ss[-lag[i]];
     if(prev.last!=Blank)update(follow[prev.captured][prev.last][key],bonus*fraction[i]/16);
   }
 }
 int capScore(const Board& b,Move m)const{return capture[moveKey(b,m)][b.victim(m)];}
 void recordCapture(const Board& b,Move m,int bonus){update(capture[moveKey(b,m)][b.victim(m)],bonus);}
 int correction(const Board& b,const Info* ss)const{
    const auto& a=adjust[b.stm];
    int r=7*a[0][maskId(b.pawnKey)]+4*a[1][maskId(b.nonPawn[0])]+4*a[2][maskId(b.nonPawn[1])]
         +3*a[3][maskId(b.lightKey)]+3*a[4][maskId(b.heavyKey)];
    if(ss->last!=Blank&&ss[-1].last!=Blank)r+=5*link[ss[-1].last][ss->last];
    return r/256;
 }
 void correct(const Board& b,const Info* ss,int error,int depth){
    auto& a=adjust[b.stm];
    int amount=std::clamp(error*std::min(depth+1,18)/5,-295,295);
    update(a[0][maskId(b.pawnKey)],amount,2048);
    update(a[1][maskId(b.nonPawn[0])],amount,2048);
    update(a[2][maskId(b.nonPawn[1])],amount,2048);
    update(a[3][maskId(b.lightKey)],amount,2048);
    update(a[4][maskId(b.heavyKey)],amount,2048);
    if(ss->last!=Blank&&ss[-1].last!=Blank)update(link[ss[-1].last][ss->last],amount,2048);
 }
};
#ifdef NJ_COMPASS_DEPTH
#ifndef NJ_COMPASS
#error "This experiment needs the quiet policy"
#endif
// The two-byte logit fits the padding between the move and its ordering score.
struct Item {
 Move move; I16 logit; int score;
 Item()=default;
 Item(Move m,int rank,int prior=0):move(m),logit(I16(prior)),score(rank){}
};
static_assert(sizeof(Item)==8);
#else
struct Item{Move move;int score;};
#endif
class Picker{
 enum Phase{First,Forcing,Normal,Late,End};
 const Board& b;const History& h;const Info* frame;Move tt;int ply;
 bool only,skip;Phase phase=First;int recipe;
 Item entry[MAX_MOVES];int n=0,bad=MAX_MOVES;
#ifdef NJ_COMPASS_DEPTH
 int meanQuiet=0,latest=0;
#endif
 void loud(){
   Moves list;b.generate<true,false>(list);
   for(Move m:list){
     if(m==tt)continue;
     int history=h.capScore(b,m);
     int value=b.captureValue(m);
     const int recapture=(recipe&8)&&frame->prior&&frame->prior.dst()==m.dst()?1150:0;
     entry[n++]={m,value*18+history-val[b.sq[m.from()]]/16+recapture};
   }
 }
 void silent(){
   Moves list;b.generate<false,true>(list);
#ifdef NJ_COMPASS_DEPTH
   int sumQuiet=0;
#endif
   U64 checkTo[6]={};
#ifdef NJ_COMPASS
   compass::Map local;
   if(recipe&(128|256))local.make(b);
#endif
   if(recipe&(1|8)){
      int king=b.ks[b.stm^1];U64 occ=b.occ();
      checkTo[P]=masks::pawn[b.stm^1][king];checkTo[N]=masks::knight[king];
      checkTo[B]=bishopMoves(king,occ);checkTo[R]=rookMoves(king,occ);
      checkTo[Q]=checkTo[B]|checkTo[R];
   }
   for(Move m:list){
     if(m==tt)continue;
     int key=moveKey(b,m);
     int score=h.qScore(b,frame,threats,m,key)+threats.incentive(type(b.sq[m.from()]),m);
#ifdef NJ_COMPASS
     // Ordering is the default. The optional depth experiment below cannot
     // prune a move, and only changes its initial reduction after legality.
#ifdef NJ_COMPASS_DEPTH
     int logit=0;
#endif
     if(recipe&(128|256)){
        const int prior=compass::score(local,b,m,threats);
        score+=(recipe&256)?2*prior:prior;
#ifdef NJ_COMPASS_DEPTH
        logit=prior;sumQuiet+=prior;
#endif
     }
#endif
     if(recipe&4096){
        int alarm=raisesThreat(b,m);
        if(alarm&&(!(threats.pawn&bit(m.dst()))||type(b.sq[m.from()])==P))
          score+=800+1090*alarm;
     }
     if(m==h.killer[ply])score+=16800;
     if(m==h.counter[frame->last])score+=5500;
     if(m.castle())score+=1200;
     if((recipe&1)&&(checkTo[type(b.sq[m.from()])]&bit(m.dst())))score+=b.see(m,-35)?9220:970;
     if(recipe&8){
       const int pc=type(b.sq[m.from()]);
       const bool checkMove=bool(checkTo[pc]&bit(m.dst()));
       if(checkMove&&!(recipe&1))score+=b.see(m,-24)?7650:140;
       if(pc==P&&rank(relative(b.stm,m.dst()))>=5&&b.see(m,0))score+=1800;
       if(frame->prior)score+=h.follow[frame->captured][frame->last][key]/2;
     }
#ifdef NJ_COMPASS_DEPTH
     entry[n++]={m,score,logit};
#else
     entry[n++]={m,score};
#endif
   }
#ifdef NJ_COMPASS_DEPTH
   // Compare the prior to the geometric mean for this move list.
   // Subtract the mean to remove position-wide shifts in the logits.
   meanQuiet=n?sumQuiet/n:0;
#endif
 }
 Item select(){
   int best=0;
   for(int i=1;i<n;i++)if(entry[i].score>entry[best].score)best=i;
   auto q=entry[best];entry[best]=entry[--n];return q;
 }
 public:
 Threats threats{};
 bool built=false;
 Picker(const Board& pos,Move hashMove,const History& memory,const Info* i,int level,bool noisyOnly,int cfg=0):
 b(pos),h(memory),frame(i),tt(hashMove),ply(level),only(noisyOnly),skip(false),recipe(cfg){
    if(tt&&(!b.pseudo(tt)||(only&&!b.noisy(tt))))tt={};
 }
 void prepare(){if(!built){threats.build(b,b.stm^1);built=true;}}
 void skipQuiet(){skip=true;}
#ifdef NJ_COMPASS_DEPTH
 int quietCredit()const{return latest;}
#endif
 Move next(){
#ifdef NJ_COMPASS_DEPTH
   latest=0;
#endif
   if(phase==First){phase=Forcing;if(tt)return tt;}
   if(phase==Forcing){
     if(n==0)loud();
     while(n){
       const Item item=select();Move m=item.move;
       if(n==0)phase=Normal;
       if(only||m.promo()||b.see(m,-h.capScore(b,m)/48))return m;
       entry[--bad]=item;
     }
     phase=Normal;
   }
   if(phase==Normal){
     if(!only&&!skip){
       if(!n){prepare();silent();}
       if(n){auto item=select();if(n==0)phase=Late;
#ifdef NJ_COMPASS_DEPTH
          // 1240 units is one natural log of odds. One additional log
          // of support buys about a quarter of a ply before rounding.
          latest=std::clamp((int(item.logit)-meanQuiet)/5,-396,684);
#endif
          return item.move;
       }
     }
     phase=Late;
   }
   if(phase==Late){
      if(bad<MAX_MOVES)return entry[bad++].move;
      phase=End;
   }
   return {};
 }
};
}

