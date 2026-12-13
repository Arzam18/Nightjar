#include "search.hpp"
#include <cstdio>
#include <new>
namespace nightjar{
void Table::resize(int mb){
 const U64 n=U64(mb)*1024*1024/sizeof(Group);
 if(n==size)return;
 auto fresh=std::make_unique<Group[]>(n);
 bucket.swap(fresh);size=n;age=0;
}
void Table::wipe(){
 age=0;
 for(U64 i=0;i<size;++i)for(auto& j:bucket[i].records){
   j.seal.store(0,std::memory_order_relaxed);j.payload.store(0,std::memory_order_relaxed);
 }
}
int Table::fullness()const{
 int hot=0;for(int i=0;i<250;i++)for(auto& e:bucket[i].records){
   auto v=e.payload.load(std::memory_order_relaxed);hot+=bool(v)&&((v>>56)&248)==age;
 }
 return hot;
}
Data Table::probe(U64 id,int ply)const{
 for(auto& e:group(id)->records){
   U64 a=e.seal.load(std::memory_order_relaxed),v=e.payload.load(std::memory_order_relaxed);
   if((a^v)!=id||!v)continue;
   int k=I16(v>>16);
   if(k>=TableZone&&k!=Unseen)k-=ply;
   else if(k<=-TableZone)k+=ply;
   return {Move(U16(v)),k,I16(v>>32),int(v>>48&255),Limit(v>>56&3),bool(v>>58&1)};
 }
 return {};
}
void Table::store(U64 id,int ply,int depth,int score,int eval,Limit bound,Move move,bool pv)const{
 int least=100000;Entry* replace=nullptr;
 for(auto& e:group(id)->records){
   U64 seal=e.seal.load(std::memory_order_relaxed),v=e.payload.load(std::memory_order_relaxed);
   int oldDepth=int(v>>48&255),ageLoss=int((age-(v>>56))&248);
   if(!v||(seal^v)==id){
     if(v){
       if(!move)move=Move(U16(v));
       if(bound!=Exact && !ageLoss && depth+3+2*pv<oldDepth)return;
     }
     replace=&e;break;
   }
   int worth=oldDepth+int(v>>58&1)*3-ageLoss;
   if(worth<least){least=worth;replace=&e;}
 }
 if(score>=TableZone)score+=ply;
 else if(score<=-TableZone)score-=ply;
 U64 data=U64(move.x)|(U64(U16(score))<<16)|(U64(U16(eval))<<32)|(U64(std::clamp(depth,0,250))<<48)|
          (U64(age|unsigned(bound)|(pv?4:0))<<56);
 replace->payload.store(data,std::memory_order_relaxed);
 replace->seal.store(id^data,std::memory_order_relaxed);
}
void Gate::reset(const Limits& lim,int turn,int guard,int strategy){
 start=milliseconds();waiting=lim.ponder;halt=false;helpersDone=false;
 visits=0;hits=0;limit=lim.nodes;hard=soft=0;clocked=false;solvingMate=lim.mate>0;
 if(lim.infinite)return;
 if(lim.fixed>=0)hard=std::max<int64_t>(1,lim.fixed-std::min<int64_t>(guard,lim.fixed/8));
 else if(lim.time[turn]>=0){
    int64_t available=std::max<int64_t>(2,lim.time[turn]-guard),inc=lim.increment[turn];
    int horizon=lim.movestogo?std::clamp(lim.movestogo,1,50):29;
    int64_t share=available/horizon+inc*79/100;
    // A conservative fallback is preserved for cyclic controls, pure sudden
    // death and extremely short clocks. In Fischer games, spend more of the
    // initial bank on contested decisions. Keep most of an increment liquid
    // when the bank has nearly run out.
    if((strategy&1024)&&!lim.movestogo&&inc>0){
       const int64_t overhead=std::min<int64_t>(inc/5,guard);
       const int64_t reserve=std::max<int64_t>(4*guard,inc*4);
       const int divisor=available<reserve?23:18;
       share=available/divisor+(inc-overhead)*93/100;
    }
    soft=std::clamp<int64_t>(share,1,lim.movestogo==1?available:std::max<int64_t>(1,available/4));
    hard=std::min<int64_t>(lim.movestogo==1?available:available*7/10,soft*425/100+2);
    hard=std::max<int64_t>(hard,1);clocked=true;
 }
}
bool TB::configure(const std::string&){largest=0;return false;}
int TB::wdl(const Board&)const{return Unseen;}
Move TB::root(const Board&,int&)const{return {};}
}
