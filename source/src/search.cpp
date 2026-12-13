#include "history.hpp"
#include "cycle.hpp"
#ifdef NJ_QUARTET
#include "quartet_reader.hpp"
#ifdef NJ_LOCKS
#include "locks_reader.hpp"
#endif
#endif
#include "endings.hpp"
#include <numeric>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <mutex>
#include <cmath>
#include <cstdlib>
namespace nightjar {
namespace {
constexpr int cutBonus(int d){return std::min(1968,118*d+15*d*d-32);}
constexpr int malus(int d){return std::min(1840,93*d+14*d*d-17);}
inline bool extreme(int s){return std::abs(s)>=TableZone;}
inline U64 ttKey(const Board& b){
 return b.hash^(U64((b.half>=12?b.half-4:0)/8)*0x568d8d356ad8cc8bull);
}
struct LogReductions {
 int table[HEIGHT+1][MAX_MOVES+1]{};
 LogReductions(){
   for(int d=1;d<=HEIGHT;d++)for(int k=1;k<=MAX_MOVES;k++)
     table[d][k]=int(1024*(.61+std::log(d)*std::log(k)/2.23));
 }
} reductions;
}
struct Worker {
 Engine& engine;
 Gate& gate;
 Table& tt;
 int id;
 nn::Accumulators nnue;
#ifdef NJ_EVALCACHE
 struct Memo{U64 key;int32_t value;};
 Memo cache[65536];
#endif
 History hist;
 Board pos[HEIGHT+6];
 Info frames[HEIGHT+PAD+6];
 PV lines[HEIGHT+6];
 U64 past[256+HEIGHT+6];
 std::vector<RootLine> roots;
 int rootDepth=0,selection=0,noPassUntil=0;
 U64 localNodes=0,reported=0,localTb=0;
 bool aborted=false;
 int scale=108,tbMax=0,recipe=0;
 Worker(Engine& e,int worker):engine(e),gate(e.gate),tt(e.tt),id(worker){clear();}
 void clear(){
   hist.clear();nnue.clear();
#ifdef NJ_EVALCACHE
   for(auto& slot:cache){slot.key=0;slot.value=INT32_MIN;}
#endif
 }
 void set(const Game& game,const std::vector<Move>& moves){
    scale=engine.opts.scale;recipe=engine.opts.recipe;
    tbMax=std::min(engine.tables.largest,engine.opts.syzygyLimit);
    aborted=false;localNodes=reported=localTb=0;rootDepth=selection=noPassUntil=0;
    pos[0]=game.pos;nnue.stack[0].set(pos[0],true);
    int n=std::min<int>(int(game.keys.size()),254);
    std::copy(game.keys.end()-n,game.keys.end(),past+257-n);
    for(int i=0;i<HEIGHT+PAD+6;i++)frames[i]=Info{};
    frames[PAD].sincePass=n-1;
    hist.soften();roots.clear();
    for(auto m:moves){RootLine r;r.move=m;roots.push_back(r);}
    if(id&&roots.size()>1){
      int k=(id*5)%int(roots.size());
      std::rotate(roots.begin(),roots.begin()+k,roots.end());
    }
 }
 inline bool stopping()const{
   return gate.halt.load(std::memory_order_relaxed)||(id&&gate.helpersDone.load(std::memory_order_relaxed));
 }
 inline bool visit(int ply){
   ++localNodes;
   if(ply>selection)selection=ply;
   if(stopping()){aborted=true;return false;}
   if(((localNodes-reported)>=256)||(gate.limit&&engine.opts.threads==1&&localNodes>=gate.limit)){
     U64 total=gate.visits.fetch_add(localNodes-reported,std::memory_order_relaxed)+(localNodes-reported);reported=localNodes;
     if((gate.limit&&total>=gate.limit)||
       (gate.hard&&!gate.waiting.load(std::memory_order_relaxed)&&gate.elapsed()>=gate.hard)){
        gate.halt.store(true,std::memory_order_relaxed);aborted=true;return false;
     }
   }
   return true;
 }
 void flush(){gate.visits.fetch_add(localNodes-reported,std::memory_order_relaxed);reported=localNodes;}
 inline int drawScore()const{return 1-2*int((localNodes>>1)&1);}
 inline bool claims(const Board& b,int ply,const Info* s)const{
   if(b.half>=100)return !b.checked()||anyLegal(b);
   if(b.insufficient())return true;
   int limit=std::min(int(b.half),s->sincePass);
   bool seen=false;
   for(int n=4;n<=limit;n+=2)if(past[256+ply-n]==b.hash){
      if(n<=ply||seen)return true;
      seen=true;
   }
   return false;
 }
 inline bool descend(const Board& b,Move m,int ply){
    auto& a=nnue.stack[ply+1];auto& next=pos[ply+1];
    if(!b.play(m,next,a.change))return false;
    a.set(next);past[257+ply]=next.hash;tt.prefetch(ttKey(next));
#ifdef NJ_EVALCACHE
    _mm_prefetch(reinterpret_cast<const char*>(cache+(next.hash>>48)),_MM_HINT_T0);
#endif
#ifdef NJ_LOOKAHEAD
    if(!next.checked()){
      for(int c=0;c<2;c++){
        const auto key=a.house[c];
        const char* p=(const char*)nn::feature(a.change.add[0],c,key).v;
        const char* q=(const char*)nn::feature(a.change.remove[0],c,key).v;
        _mm_prefetch(p,_MM_HINT_T0);_mm_prefetch(q,_MM_HINT_T0);
        _mm_prefetch(p+64,_MM_HINT_T0);_mm_prefetch(q+64,_MM_HINT_T0);
        if(a.change.nr>1)_mm_prefetch((const char*)nn::feature(a.change.remove[1],c,key).v,_MM_HINT_T0);
      }
    }
#endif
    return true;
 }
 inline int rawEval(int ply){
   const Board& b=pos[ply];
#ifdef NJ_EVALCACHE
   auto& item=cache[b.hash>>48];
   if(item.key!=b.hash||item.value==INT32_MIN){
      item.key=b.hash;
      item.value=nnue.evaluate(ply,b);
   }
   return nn::Accumulators::cp(item.value,scale);
#else
   return nn::Accumulators::cp(nnue.evaluate(ply,b),scale);
#endif
 }
 inline int adjusted(int raw,const Board& b,Info* s)const{
   int v=raw+hist.correction(b,s);
   if(b.half>12)v=v*(116-b.half)/104;
   return std::clamp(v,-2990,2990);
 }
 inline int terminalAtHeight(const Board& b,int ply){
    if(b.checked()&&!anyLegal(b))return ply-Mate;
    return rawEval(ply);
 }
 inline bool likelyStalemate(const Board& b)const{
    if(b.checked())return false;
    U64 p=b.pcs(b.stm,P);
    U64 push=(b.stm?p>>8:p<<8)&~b.occ();
    if(push&&!(b.pinned(b.stm)&p))return false;
    return !anyLegal(b);
 }
 int quiet(int alpha,int beta,int ply,bool pv);
 int explore(int depth,int alpha,int beta,int ply,bool pv,bool cut,Move excluded={});
 int top(int d,int alpha,int beta,int index);
 void reportLine(const RootLine&,int,int,const Reporter&,int flag=0);
 Answer iterate(const Limits&,const Reporter&);
};
int Worker::quiet(int alpha,int beta,int ply,bool pv){
 lines[ply].n=0;
 if(!visit(ply))return 0;
 const Board& b=pos[ply];Info* s=frames+ply+PAD;
 if(claims(b,ply,s))return drawScore();
 if(count(b.occ())==3)return exactThree(b,ply);
#ifdef NJ_QUARTET
 if(!gate.solvingMate&&!b.rights&&count(b.occ())==4)return quartet::score(b,ply);
#ifdef NJ_LOCKS
 if(!gate.solvingMate&&count(b.occ())==5&&locks::applies(b))return locks::score(b,ply);
#endif
#endif
 if(ply>=HEIGHT-1)return terminalAtHeight(b,ply);
 const int incoming=alpha;
 const U64 key=ttKey(b);auto data=tt.probe(key,ply);
 if(!pv&&data&&data.covers(alpha,beta))return data.score;
 const bool check=b.checked();
 int best=-Infinity,raw=Unseen,limit=-Infinity;
 if(!check){
    raw=data.eval==Unseen?rawEval(ply):data.eval;
    best=adjusted(raw,b,s);
    if(data&&!extreme(data.score)&&((data.bound&Lower&&data.score>best)||(data.bound&Upper&&data.score<best)))best=data.score;
    if(best>=beta){
       if(best>0&&count(b.side[b.stm])<=3&&likelyStalemate(b))return 0;
       best=(best+beta)/2;
       if(!data)tt.store(key,ply,0,best,raw,Lower,{},pv);
       return best;
    }
    if(best>alpha)alpha=best;
    limit=best+134;
 }
 Picker picker(b,data.move,hist,s,ply,!check,recipe&8);
 int legal=0;Move bestMove{};
 for(Move m=picker.next();m;m=picker.next()){
    if(!check&&!m.promo()&&!m.ep()&&best>-TableZone){
       if(limit+b.captureValue(m)<alpha&&!b.tacticalCheck(m)){
          best=std::max(best,limit+b.captureValue(m));continue;
       }
       if(!b.see(m,-42)&&!((recipe&1)&&b.tacticalCheck(m)))continue;
       if(legal>=4&&m.to()!=s->prior.to()&&!b.tacticalCheck(m))continue;
    }
    if(!descend(b,m,ply))continue;
    bool noisy=b.noisy(m);
    (s+1)->arrive(m,moveKey(b,m),noisy,0,s->sincePass+1,s->extension);
    ++legal;
    int v=-quiet(-beta,-alpha,ply+1,pv);
    if(aborted)return 0;
    if(v>best){
       best=v;
       if(v>alpha){
         bestMove=m;alpha=v;
         if(pv)lines[ply].pair(m,lines[ply+1]);
         if(v>=beta)break;
       }
    }
 }
 if(!legal){
   if(check)return -Mate+ply;
   if(likelyStalemate(b))return 0;
 }
 Limit bound=best>=beta?Lower:best>incoming?Exact:Upper;
 if(bound==Lower&&!extreme(best))best=(best*3+beta)/4;
 tt.store(key,ply,0,best,raw,bound,bestMove,pv||data.pv);
 return best;
}
int Worker::explore(int depth,int alpha,int beta,int ply,bool pv,bool cut,Move excluded){
 if(depth<=0)return quiet(alpha,beta,ply,pv);
 lines[ply].n=0;
 if(!visit(ply))return 0;
 Board& b=pos[ply];Info* s=frames+ply+PAD;
 if(claims(b,ply,s))return drawScore();
 if(count(b.occ())==3)return exactThree(b,ply);
#ifdef NJ_QUARTET
 if(!gate.solvingMate&&!excluded&&!b.rights&&count(b.occ())==4)return quartet::score(b,ply);
#ifdef NJ_LOCKS
 if(!gate.solvingMate&&!excluded&&count(b.occ())==5&&locks::applies(b))return locks::score(b,ply);
#endif
#endif
 if(ply>=HEIGHT-2)return terminalAtHeight(b,ply);
 // Cut off only at a score guaranteed even if the child's draw noise
 // is unfavorable. Never use an excluded move to support a bound.
 if((recipe&512)&&!pv&&!excluded&&beta<=-1&&ply>=3&&b.half>=3&&closingCycle(pos,ply,s->sincePass))
   return -1;
 depth=std::min(depth,HEIGHT-2);
 alpha=std::max(alpha,ply-Mate);beta=std::min(beta,Mate-ply-1);
 if(alpha>=beta)return alpha;
 const int incoming=alpha;
 const U64 key=ttKey(b);
 const bool check=b.checked();
 Data data=excluded?Data{}:tt.probe(key,ply);
 Move hash=data.move;
 const bool pvEntry=pv||data.pv;
 const bool hashTactical=hash&&b.noisy(hash);
 if(!pv&&data.depth>=depth&&data.covers(alpha,beta)&&b.half<92){
   if(hash&&!hashTactical&&data.score>=beta&&b.pseudo(hash)){
     Threats risk;risk.build(b,b.stm^1);
     hist.reinforce(b,s,risk,hash,cutBonus(depth)/2);
   }
   return data.score;
 }
 int best=-Infinity,ceiling=Infinity;
 if(tbMax>0&&!excluded&&!b.rights&&!b.half){
   int men=count(b.occ());
   if(men<=tbMax&&(men<tbMax||depth>=engine.opts.syzygyDepth)){
      int res=engine.tables.wdl(b);
      if(res!=Unseen){
        ++localTb;gate.hits.fetch_add(1,std::memory_order_relaxed);
        int val=res*(TableWin-ply);
        if(!res||val>=beta||val<=alpha){
          Limit f=res==0?Exact:(res>0?Lower:Upper);
          if(!res||res>0&&val>=beta||res<0&&val<=alpha){
             tt.store(key,ply,depth+5,val,Unseen,f,{},pvEntry);
             return val;
          }
        }
        if(pv){
          if(res>0)alpha=best=std::max(alpha,val);
          else if(res<0)ceiling=val;
        }
      }
   }
 }
 s->wasCheck=check;s->ordinal=0;s->raw=s->eval=Unseen;
 (s+1)->cutoffs=0;
 hist.killer[ply+1]={};
 int stat=Unseen,corr=0;
 int staticSwing=0;
 bool improving=false;
 if(!check){
    s->raw=data.eval!=Unseen?data.eval:rawEval(ply);
    s->eval=stat=adjusted(s->raw,b,s);
    corr=stat-s->raw;
    if(s[-1].eval!=Unseen&&s->prior&&!s[-1].wasCheck)staticSwing=std::clamp(stat+s[-1].eval,-250,250);
    int twoBack=s[-2].eval!=Unseen?s[-2].eval:s[-4].eval;
    improving=twoBack!=Unseen&&stat>twoBack;
    if(data&&!extreme(data.score)&&((data.bound&Lower&&data.score>stat)||(data.bound&Upper&&data.score<stat)))stat=data.score;
    if(!excluded&&s->last!=Blank&&!s->captured&&s[-1].eval!=Unseen&&!s[-1].wasCheck){
       History::update(hist.staticDelta[s->last],std::clamp(-12*(s->eval+s[-1].eval),-1150,1150),8192);
    }
 }
 if(!excluded&&!check&&!pv&&!extreme(beta)){
   const int trust=std::min(125,std::abs(corr));
   const int uncertainty=recipe&16?std::max(-24,std::abs(staticSwing)/2-24):0;
   if(depth<=3&&stat+((recipe&2)?324:211)+depth*depth*51<alpha){
      int q=quiet(alpha,beta,ply,false);if(aborted)return 0;
      if(q<=alpha)return q;
   }
   if(!pvEntry&&depth<=8&&stat-(((recipe&2)?65:77)*depth-(improving?54:0)+trust+uncertainty)>=beta&&((recipe&2)||!hash||hashTactical)&&stat<2500){
      if(!b.pieces(b.stm)&&likelyStalemate(b))return 0;
      return beta+(stat-beta)*2/3;
   }
   if(depth>=3&&s->prior&&ply>=noPassUntil&&stat>=beta&&s->eval>=beta-21*depth+44&&
       b.pieces(b.stm)&&(!data||data.bound!=Upper||data.score>=beta)){
      const int reduction=((recipe&2)?4+depth/3+std::min(3,(stat-beta)/166):3+depth/3+std::min(3,(stat-beta)/173))
         +int((recipe&16)&&cut&&improving&&depth>=6&&std::abs(staticSwing)<45);
      Board& next=pos[ply+1];b.pass(next);
      nnue.stack[ply+1].change.clear();nnue.stack[ply+1].set(next);
      past[257+ply]=next.hash;
      (s+1)->arrive({},Blank,false,0,0,s->extension);
      int result=-explore(depth-reduction,-beta,1-beta,ply+1,false,!cut);
      if(aborted)return 0;
      if(result>=beta&&result<TableZone){
        if(depth<13||noPassUntil>0)return result;
        const int old=noPassUntil;noPassUntil=ply+2*(depth-reduction)/3;
        const Info saved=*s;
        int verify=explore(depth-reduction,beta-1,beta,ply,false,false);
        *s=saved;noPassUntil=old;
        if(aborted)return 0;
        if(verify>=beta)return result;
      }
   }
   if(depth>=5&&stat+370>=beta){
      int threshold=beta+179-(improving?46:0);
      if(!(data.depth>=depth-3&&data.score<threshold)){
        Picker p(b,hash,hist,s,ply,true);int tried=0;
        for(Move m=p.next();m&&tried<5;m=p.next()){
           if(!b.see(m,threshold-s->eval)||!descend(b,m,ply))continue;
           (s+1)->arrive(m,moveKey(b,m),true,0,s->sincePass+1,s->extension);++tried;
           int v=-quiet(-threshold,1-threshold,ply+1,false);if(aborted)return 0;
           if(v>=threshold)v=-explore(depth-4,-threshold,1-threshold,ply+1,false,!cut);
           if(aborted)return 0;
           if(v>=threshold){
              tt.store(key,ply,depth-3,v,s->raw,Lower,m,pvEntry);
              return extreme(v)?v:v-(threshold-beta);
           }
        }
      }
   }
 }
 if(!hash&&!excluded&&depth>=5&&(pv||cut))depth--;
 // Compare full-time policy ordering with a cheaper higher-depth-only pass.
 int sorting=recipe;
 if((recipe&2048)&&depth<=2)sorting&=~(128|256);
 Picker picker(b,hash,hist,s,ply,false,sorting);
 Move better{},seenQuiets[96],seenCaptures[48];
 int countQ=0,countC=0,tried=0;
 const bool canPrune=b.pieces(b.stm)!=0;
 bool shortened=false;
 for(Move m=picker.next();m;m=picker.next()){
   if(m==excluded)continue;
   const bool tactical=b.noisy(m);
   const int k=moveKey(b,m);
   int h;
   if(tactical)h=hist.capScore(b,m);
   else {picker.prepare();h=hist.qScore(b,s,picker.threats,m,k);}
   int ordinal=tried+1;
   int reduction=reductions.table[depth][ordinal];
   if(!pv)reduction+=544;
   if(!improving)reduction+=510;
   if(cut)reduction+=(recipe&2)?1668:1250;
   if(recipe&2){
     if(!tactical&&!pv)reduction+=340;
     if(!hash)reduction+=279;
     if(ordinal<4)reduction-=386;
   }
   if(pvEntry)reduction-=665;
   if(hashTactical&&!tactical)reduction+=721;
   if((s+1)->cutoffs>=3)reduction+=587;
   if(m==hist.killer[ply])reduction-=817;
   if((recipe&4)&&!tactical){
     if(m==hist.counter[s->last])reduction-=815;
     if(ordinal<4&&hash&&data.score<alpha-97)reduction-=432;
     if(pv&&h<0)reduction-=285;
     if(h>10000&&depth>=4)reduction-=568;
   }
   if(tactical)reduction-=1187;
   reduction-=std::clamp(h/(tactical?6:13),-2620,3440);
   reduction-=std::min(std::abs(corr)*6,722);
   // Spend a little more on high-variance replies. Stable positions with
   // several already-searched siblings get the matching extra reduction.
   if(recipe&16){
     reduction+=std::clamp(206-5*std::abs(staticSwing),-820,206);
     if(!tactical&&s->captured&&s->prior&&s->stat<0)reduction-=377;
     if(!check&&depth>4&&ordinal>5&&cut&&stat>=beta+95)reduction+=323;
   }
   if(recipe&8){
     if(tactical&&s->prior&&s->prior.dst()==m.dst())reduction-=769;
     if(!tactical&&m==hist.counter[s->last]&&depth>=3)reduction-=680;
     if(!tactical&&h>8000&&tried<4)reduction-=423;
   }
   if(recipe&8192){
      // Save work on ordinary late cut-node alternatives. Protect close
      // alternatives on the principal line and before a likely recapture.
      if(!pvEntry&&!check&&!tactical&&depth>=4){
         if(cut)reduction+=326;
         if(!hash&&ordinal>3)reduction+=250;
         if(!improving&&h<=0&&ordinal>5)reduction+=280;
      }
      if(pv&&ordinal<=4&&depth>5)reduction-=305;
      if(tactical&&s->prior&&m.dst()==s->prior.dst())reduction-=352;
      if(corr<-66||corr>66)reduction-=256;
   }
   const bool pressure=(recipe&4096)&&!tactical&&depth<=7&&ordinal<=9&&!check&&raisesThreat(b,m)&&b.see(m,-52);
   if(pressure)reduction-=733;
   const int reduced=std::max(0,depth-1-std::max(0,reduction/1024));
   const bool direct=(recipe&(1|32))&&b.tacticalCheck(m);
   if(tried&&best>-TableZone&&!check&&canPrune&&!direct&&!pressure){
     if(!tactical){
       if(!pv&&depth<=8&&ordinal>(3+depth*depth)/(improving?1:2)){picker.skipQuiet();continue;}
       if(!pv&&reduced<5&&h< -4880-2900*reduced)continue;
       if(!pv&&reduced<=7&&s->eval+118+90*reduced+h/128<=alpha&&!b.tacticalCheck(m)){
          if(!(recipe&32))picker.skipQuiet();
          continue;
       }
       if(depth<10&&!b.see(m,(recipe&4)?-87*depth:-68*depth))continue;
     }else if(depth<=8&&!m.promo()){
       if(!pv&&depth<=4&&s->eval+147+131*depth+b.captureValue(m)+h/54<=alpha&&!b.tacticalCheck(m))continue;
       if(!b.see(m,-23*depth*depth))continue;
     }
   }
   int extension=0;
   if(!excluded&&m==hash&&depth>=6+(pv?1:0)&&data.depth>=depth-3&&
        (data.bound&Lower)&&!extreme(data.score)&&ply<rootDepth*2){
      const int barrier=data.score-depth*(pvEntry?2:3);
      Info saved=*s;
      int alt=explore((depth-1)/2,barrier-1,barrier,ply,false,cut,m);
      *s=saved;
      if(aborted)return 0;
      if(alt<barrier){
         extension=1;
         if(!pv&&alt<barrier-28&&s->extension<=5)extension++;
      }else if(alt>=beta&&!extreme(alt))return alt;
      else if(data.score>=beta)extension=pv?-1:-2;
      else if(cut)extension=-1;
   }
   if(!descend(b,m,ply))continue;
   const bool givesCheck=pos[ply+1].checked();
   bool prolong=!(recipe&16384)||pv||tactical||depth<=6||h>2500||check;
   if(!extension&&prolong&&givesCheck&&depth>=2&&ply<2*rootDepth&&b.see(m,0))extension=1;
   ++tried;s->ordinal=tried;
   if(givesCheck)reduction-=(recipe&1)?2060:(recipe&32)?1540:1024;
   if((recipe&32)&&givesCheck&&!extension&&pv&&depth>=4&&ply<rootDepth&&b.see(m,-97))extension=1;
   if(check)reduction-=629;
#ifdef NJ_COMPASS_DEPTH
   if(!check&&!tactical&&!givesCheck&&!pressure&&depth>=3&&tried>=2){
      // If history disagrees with the policy, a neglected high-prior move
      // can recover depth. Spare the main line, killers and strong history
      // from extra reductions in the other direction.
      int credit=picker.quietCredit();
      if(credit>0||(!pvEntry&&h<3500&&m!=hist.killer[ply]&&m!=hist.counter[s->last]))
          reduction-=credit;
   }
#endif
   int nextDepth=depth-1+extension;
   (s+1)->arrive(m,k,tactical,h,s->sincePass+1,s->extension+int(extension>1));
   int value=-Infinity;
   if(depth>=3&&tried>1+int(pv)&&nextDepth>=2&&(!tactical||!pvEntry||cut)){
      int r=std::clamp(reduction/1024,0,nextDepth-1);
      int smaller=nextDepth-r;
      value=-explore(smaller,-alpha-1,-alpha,ply+1,false,true);
      if(aborted)return 0;
      if(value>alpha&&r>0){
        if(value>best+63+2*nextDepth&&ply<rootDepth*2&&r>=2)++nextDepth;
        else if(value<best+7&&nextDepth>2)--nextDepth;
        value=-explore(nextDepth,-alpha-1,-alpha,ply+1,false,!cut);
        if(aborted)return 0;
        if(!tactical&&s->last!=Blank)
          History::update(hist.follow[s->captured][s->last][k],value>alpha?cutBonus(depth)/2:-malus(depth)/3);
      }
   }else if(!pv||tried>1){
      value=-explore(nextDepth,-alpha-1,-alpha,ply+1,false,!cut);
      if(aborted)return 0;
   }
   if(pv&&(tried==1||value>alpha)){
     value=-explore(nextDepth,-beta,-alpha,ply+1,true,false);
     if(aborted)return 0;
   }
   if(value>best){
      best=value;
      if(value>alpha){
        better=m;alpha=value;
        if(pv)lines[ply].pair(m,lines[ply+1]);
        if(alpha>=beta){s->cutoffs++;break;}
        if(!shortened&&depth>=4&&depth<=11&&tried>1&&!extreme(value)){--depth;shortened=true;}
      }
   }
   if(m!=better){
      if(!tactical&&countQ<96)seenQuiets[countQ++]=m;
      if(tactical&&countC<48)seenCaptures[countC++]=m;
   }
 }
 if(!tried)return excluded?incoming:(check?ply-Mate:0);
 best=std::min(best,ceiling);
 if(better&&best>=beta&&!excluded){
   const int credit=cutBonus(depth+(best>beta+70)),loss=malus(depth);
   if(!b.noisy(better)){
      hist.killer[ply]=better;
      if(s->last!=Blank)hist.counter[s->last]=better;
      picker.prepare();hist.reinforce(b,s,picker.threats,better,credit);
      for(int i=0;i<countQ;++i)hist.reinforce(b,s,picker.threats,seenQuiets[i],-loss);
   }else hist.recordCapture(b,better,credit);
   for(int i=0;i<countC;++i)hist.recordCapture(b,seenCaptures[i],-loss);
 }
 if(!excluded){
    Limit bound=best>=beta?Lower:best>incoming?Exact:Upper;
    tt.store(key,ply,depth,best,s->raw,bound,better,pvEntry);
    if((recipe&4)&&s->last!=Blank&&!check&&!s->captured&&s[-1].last!=Blank&&s[-1].ordinal<4){
       auto& prior=hist.follow[s[-1].captured][s[-1].last][s->last];
       if(best<=incoming)History::update(prior,cutBonus(depth)/3);
       else if(best>=beta)History::update(prior,-malus(depth)/3);
    }
    if(!check&&(!better||!b.noisy(better))&&!extreme(best)&&
       (bound==Exact||(bound==Lower&&best>s->eval)||(bound==Upper&&best<s->eval)))
      hist.correct(b,s,best-s->eval,depth);
 }
 return best;
}
int Worker::top(int d,int alpha,int beta,int index){
 const Board& b=pos[0];Info* s=frames+PAD;
 const int startAlpha=alpha;
 int best=-Infinity;size_t which=index;
 s->wasCheck=b.checked();s->eval=s->raw=s->wasCheck?Unseen:rawEval(0);s->stat=0;
 lines[0].n=0;
 for(size_t k=index;k<roots.size();k++){
    RootLine& r=roots[k];Move m=r.move;
    const U64 old=localNodes;
    if(!descend(b,m,0))continue;
    int ordinal=int(k)-index+1;s->ordinal=ordinal;
    auto child=s+1;
    child->arrive(m,moveKey(b,m),b.noisy(m),0,s->sincePass+1,0);
    int v=-Infinity,next=d-1;
    if(ordinal>1){
       int reduction=0;
       if(ordinal>3&&d>=4&&!pos[1].checked()&&!child->captured)
         reduction=std::clamp(reductions.table[d][ordinal]/1024-1,0,d-3);
       v=-explore(next-reduction,-alpha-1,-alpha,1,false,true);
       if(aborted)return 0;
       if(reduction&&v>alpha)v=-explore(next,-alpha-1,-alpha,1,false,true);
       if(aborted)return 0;
    }
    if(ordinal==1||v>alpha){
       v=-explore(next,-beta,-alpha,1,true,false);
       if(aborted)return 0;
    }
    r.spent+=localNodes-old;
    if(ordinal==1||v>alpha){
       r.pv.pair(m,lines[1]);r.score=v;r.depth=d;
    }
    if(v>best){best=v;which=k;}
    if(v>alpha){
       alpha=v;
       if(alpha>=beta)break;
    }
 }
 if(which!=size_t(index))std::rotate(roots.begin()+index,roots.begin()+which,roots.begin()+which+1);
 if(index==0)tt.store(ttKey(b),0,d,best,s->raw,best>=beta?Lower:best<=startAlpha?Upper:Exact,roots.front().move,true);
 return best;
}
void Worker::reportLine(const RootLine& r,int d,int index,const Reporter& out,int flag){
 if(!out)return;
 int64_t elapsed=std::max<int64_t>(gate.elapsed(),1);
 U64 total=gate.visits.load(std::memory_order_relaxed)+(localNodes-reported);
 std::ostringstream text;
 text<<"info depth "<<d<<" seldepth "<<std::max(selection,d)<<" multipv "<<index+1<<" score ";
 if(std::abs(r.score)>=MateZone){
   int steps=(Mate-std::abs(r.score)+1)/2;
   text<<"mate "<<(r.score>0?steps:-steps);
 }else text<<"cp "<<r.score;
 if(flag)text<<(flag>0?" lowerbound":" upperbound");
 text<<" nodes "<<total<<" nps "<<total*1000/elapsed<<" hashfull "<<tt.fullness()
     <<" tbhits "<<gate.hits.load(std::memory_order_relaxed)<<" time "<<elapsed<<" pv";
 for(int i=0;i<r.pv.n;i++)text<<' '<<r.pv.line[i].text(engine.opts.frc);
 out(text.str());
}
Answer Worker::iterate(const Limits& limit,const Reporter& reporter){
 int maxDepth=limit.depth?std::min(HEIGHT-4,limit.depth):HEIGHT-4;
 if(limit.mate)maxDepth=std::min(2*limit.mate,maxDepth);
 const int countPV=id?1:std::min<int>(engine.opts.multi,int(roots.size()));
 Answer result;result.best=roots[0].move;
 int stable=0,lastEval=0;
 int64_t lastReport=-200;
 std::array<int,5> previous{};
 for(int d=1;d<=maxDepth&&!stopping();++d){
   if(id&&d>4&&d<maxDepth&&((d+id*7)%(5+id%4)==1))++d;
   rootDepth=d;selection=d;
   if(d>=2){
     const int fixed=std::min<int>(roots.size(),countPV);
     std::stable_sort(roots.begin()+fixed,roots.end(),[](auto& p,auto& q){return p.spent>q.spent;});
   }
   for(auto& r:roots)r.spent=0;
   const auto oldNodes=localNodes;
   for(int i=0;i<countPV;i++){
     int center=roots[i].mean==Unseen?roots[i].score:roots[i].mean;
     int width=(d>=5&&std::abs(center)<TableZone)?(16+std::min(96,std::abs(center)/25)):Infinity;
     int alpha=width>=Infinity?-Infinity:std::max(-Infinity,center-width);
     int beta=width>=Infinity?Infinity:std::min(Infinity,center+width);
     int highCount=0;
     while(!stopping()){
       int applied=d-std::min({highCount,2,d/4});
       int v=top(applied,alpha,beta,i);
       if(aborted)break;
       if(v<=alpha){
         if(!id&&gate.elapsed()-lastReport>1300){reportLine(roots[i],d,i,reporter,-1);lastReport=gate.elapsed();}
         beta=(alpha+beta)/2;
         alpha=std::max(-Infinity,v-width);highCount=0;
       }else if(v>=beta){
         if(!id&&gate.elapsed()-lastReport>1300){reportLine(roots[i],d,i,reporter,1);lastReport=gate.elapsed();}
         beta=std::min(Infinity,v+width);++highCount;
       }else{
         RootLine& r=roots[i];r.mean=r.mean==Unseen?v:(r.mean+2*v)/3;
         break;
       }
       width=std::min(Infinity,width*17/10+5);
       if(width>3800){alpha=-Infinity;beta=Infinity;highCount=0;}
     }
     if(aborted||stopping())break;
   }
   if(aborted||stopping())break;
   if(countPV>1)std::stable_sort(roots.begin(),roots.begin()+countPV,[](auto& a,auto& b){return a.score>b.score;});
   const auto& front=roots[0];
   stable=front.move==result.best?stable+1:0;
   result.best=front.move;result.depth=d;result.seldepth=selection;
   result.score=front.score;result.pv=front.pv;
   result.ponder=front.pv.n>=2?front.pv.line[1]:Move{};
   if(id)continue;
   int64_t elapsed=gate.elapsed();
   if(elapsed>=lastReport+70||d<=4||d==maxDepth||countPV>1){
     for(int k=0;k<countPV;k++)reportLine(roots[k],d,k,reporter);
     lastReport=elapsed;
   }
   bool wait=gate.waiting.load(std::memory_order_relaxed);
   if(!wait&&!limit.infinite){
      if(limit.mate&&result.score>=Mate-2*limit.mate)break;
      if(gate.clocked&&d>=3){
        double share=double(front.spent)/std::max<U64>(1,localNodes-oldNodes);
        const int decline=std::max(lastEval,previous[d%5])-result.score;
        double confidence=std::clamp(1.28-std::min(stable,8)*.087,.64,1.28);
        double pressure=std::clamp(1.0+decline/174.,.75,1.77);
        double focus=std::clamp(1.62-1.36*share,.54,1.53);
        double target=gate.soft*confidence*pressure*focus;
        if(recipe&64){
           const int phase=pos[0].phase();
           const double stage=phase>=18?1.09:(phase<=7?.91:1.04);
           const double trouble=std::clamp((std::abs(lastEval-result.score)-22)/185.,-.105,.42);
           const double defense=lastEval>-260&&result.score<-65&&decline>37?1.24:1.0;
           const double settled=std::abs(result.score)>510&&stable>=4?.52:1.;
           target=std::min<double>(gate.hard*.77,target*stage*(1.+trouble)*defense*settled);
        }
        if(roots.size()==1)target=std::min(target,6.);
        if(elapsed>=target||elapsed>=gate.hard*.8)break;
      }
      if(result.score>=MateZone&&d>=Mate-result.score+2&&(gate.hard>0||limit.mate))break;
      if(gate.hard&&elapsed>=gate.hard)break;
   }
   previous[d%5]=lastEval;lastEval=result.score;
 }
 if(!id&&result.depth&&reporter&&gate.elapsed()!=lastReport){
   RootLine completed;
   completed.move=result.best;completed.pv=result.pv;completed.score=result.score;
   if(countPV==1)reportLine(completed,result.depth,0,reporter);
 }
 result.nodes=localNodes;result.hits=localTb;
 flush();
 return result;
}
Engine::Engine(){tt.resize(opts.hash);staff(1);}
Engine::~Engine(){if(tables.largest)tables.configure("");}
void Engine::staff(int n){
 n=std::clamp(n,1,64);
 while((int)pool.size()>n)pool.pop_back();
 while((int)pool.size()<n)pool.emplace_back(std::make_unique<Worker>(*this,(int)pool.size()));
 opts.threads=n;
}
void Engine::clear(){tt.wipe();for(auto& w:pool)w->clear();}
void Engine::prepare(const Limits& lim,int turn){
 gate.reset(lim,turn,opts.overhead,opts.recipe);tt.advance();
}
Answer Engine::run(const Game& game,const Limits& lim,Reporter reporter){
 const Board& b=game.pos;
 std::vector<Move> legal;Moves list;b.all(list);
 Board temp;Shift d;
 for(Move m:list){
   if(lim.strict&&std::find(lim.rootMoves.begin(),lim.rootMoves.end(),m)==lim.rootMoves.end())continue;
   if(b.play(m,temp,d))legal.push_back(m);
 }
 Answer a;
 if(legal.empty()){
   a.score=b.checked()?-Mate:0;
   if(reporter)reporter(b.checked()?"info depth 0 score mate 0 nodes 0":"info depth 0 score cp 0 nodes 0");return a;
 }
 if(tables.largest&&count(b.occ())<=opts.syzygyLimit&&!lim.strict&&opts.multi==1&&!lim.infinite&&!lim.ponder){
   int s=0;Move best=tables.root(b,s);
   if(best){
      a.best=best;a.score=s;a.depth=1;a.pv.line[0]=best;a.pv.n=1;a.nodes=1;a.hits=1;
      if(reporter)reporter("info depth 1 seldepth 1 multipv 1 score cp "+std::to_string(s)+" nodes 1 tbhits 1 time "+std::to_string(gate.elapsed())+" pv "+best.text(opts.frc));
      return a;
   }
 }
#ifdef NJ_QUARTET
 const bool atFour=!b.rights&&count(b.occ())==4;
#ifdef NJ_LOCKS
 const bool atFive=locks::applies(b);
#else
 const bool atFive=false;
#endif
 if((atFour||atFive)&&opts.multi==1&&!lim.ponder&&!lim.infinite&&!lim.mate&&!lim.depth){
    int s=0;
#ifdef NJ_LOCKS
    const Move best=atFive?locks::pick(game,legal,s):quartet::pick(game,legal,s);
#else
    const Move best=quartet::pick(game,legal,s);
#endif
    if(best){
       a.best=best;a.score=s;a.depth=1;a.pv.line[0]=best;a.pv.n=1;a.nodes=legal.size();
       if(reporter){
          int countMoves=(Mate-std::abs(s)+1)/2;
          std::string val=std::abs(s)>=MateZone?"mate "+std::to_string(s>0?countMoves:-countMoves):"cp "+std::to_string(s);
          reporter("info depth 1 seldepth 1 multipv 1 score "+val+" nodes "+std::to_string(a.nodes)+" tbhits 0 time "+std::to_string(gate.elapsed())+" pv "+best.text(opts.frc));
       }
       return a;
    }
 }
#endif
 Move previous=tt.probe(ttKey(b),0).move;
 auto index=std::find(legal.begin(),legal.end(),previous);if(index!=legal.end())std::iter_swap(index,legal.begin());
 for(auto& w:pool)w->set(game,legal);
 std::vector<std::thread> helpers;helpers.reserve(pool.size()-1);
 std::vector<Answer> votes(pool.size());
 for(int i=1;i<(int)pool.size();i++){
   try{helpers.emplace_back([&,i]{votes[i]=pool[i]->iterate(lim,{});});}catch(const std::system_error&){break;}
 }
 votes[0]=pool[0]->iterate(lim,reporter);
 gate.helpersDone=true;
 for(auto& job:helpers)job.join();
 int winner=0;
 if(opts.multi==1&&pool.size()>1&&votes[0].depth>=3&&std::abs(votes[0].score)<TableZone){
    int low=votes[0].score;
    for(auto& z:votes)if(z.depth>=votes[0].depth-2)low=std::min(low,z.score);
    long highest=-1;
    for(int j=0;j<(int)votes.size();j++){
      const auto& z=votes[j];
      if(!z.best||z.depth<votes[0].depth-2||z.score<=-TableZone)continue;
      if(z.score>=MateZone){winner=j;break;}
      long weight=0;
      for(auto& v:votes)if(v.best==z.best&&v.depth>=votes[0].depth-2)
         weight+=std::clamp(v.score-low+20,1,155)*std::max(1,v.depth-votes[0].depth+4);
      if(weight>highest||(weight==highest&&z.depth>votes[winner].depth)){winner=j;highest=weight;}
    }
 }
 a=votes[winner];a.nodes=gate.visits.load();a.hits=gate.hits.load();
 if(winner&&reporter){
   RootLine choice;choice.move=a.best;choice.pv=a.pv;choice.score=a.score;
   pool[0]->selection=a.seldepth;
   pool[0]->reportLine(choice,a.depth,0,reporter);
 }
 if(!a.best)a.best=legal.front();
 return a;
}
}

