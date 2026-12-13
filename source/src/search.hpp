#pragma once
#include "eval.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <thread>
namespace nightjar {
constexpr int Infinity=32000,Mate=31000,MateZone=Mate-HEIGHT,TableWin=29000,TableZone=TableWin-HEIGHT,Unseen=32222;
enum Limit:int{Empty=0,Upper=1,Lower=2,Exact=3};
struct Data {
 Move move{};int score=Unseen,eval=Unseen,depth=-1;Limit bound=Empty;bool pv=false;
 bool covers(int a,int b)const{return bound==Exact||(bound==Lower&&score>=b)||(bound==Upper&&score<=a);}
 explicit operator bool()const{return bound!=Empty;}
};
struct Entry{std::atomic<U64> seal{0},payload{0};};
struct alignas(64) Group{Entry records[4];};
struct Table{
 std::unique_ptr<Group[]> bucket;
 U64 size=0;U8 age=0;
 void resize(int mb);
 void wipe();
 int fullness()const;
 void advance(){age=U8((age+8)&248);}
 Group* group(U64 key)const{
    return &bucket[U64((__uint128_t(key)*size)>>64)];
 }
 void prefetch(U64 key)const{_mm_prefetch(reinterpret_cast<const char*>(group(key)),_MM_HINT_T0);}
 Data probe(U64 key,int ply)const;
 void store(U64 key,int ply,int depth,int score,int eval,Limit bound,Move move,bool pv)const;
};
struct Options {
 int threads=1,hash=64,multi=1,overhead=18,syzygyLimit=6,syzygyDepth=2;
 bool frc=false,ponder=false,showWdl=false;
 int scale=108;
#ifdef NJ_RECIPE
 int recipe=NJ_RECIPE;
#else
 int recipe=0;
#endif
};
struct Limits {
 int depth=0,mate=0,movestogo=0;
 int64_t time[2]={-1,-1},increment[2]={0,0},fixed=-1;
 U64 nodes=0;bool infinite=false,ponder=false,strict=false;
 std::vector<Move> rootMoves;
};
struct Game{
 Board pos;
 std::vector<U64> keys;
 void start(const Board& b){pos=b;keys.assign(1,b.hash);}
 bool append(std::string_view text,bool frc){
   Move m=pos.parse(text,frc);if(!m)return false;
   Board v;Shift d;if(!pos.play(m,v,d))return false;
   if(v.half==0||v.rights!=pos.rights)keys.clear();
   keys.push_back(v.hash);pos=v;return true;
 }
};
struct TB {
 int largest=0;
 bool configure(const std::string&);
 int wdl(const Board&)const;
 Move root(const Board&,int&)const;
};
inline int64_t milliseconds(){
 return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
using Reporter=std::function<void(const std::string&)>;
struct Gate {
 std::atomic<bool> halt{false},waiting{false},helpersDone{false};
 std::atomic<int64_t> start{0};
 std::atomic<U64> visits{0},hits{0};
 int64_t hard=0,soft=0;
 U64 limit=0;
 bool clocked=false,solvingMate=false;
 void reset(const Limits&,int turn,int guard,int strategy=0);
 void ponderHit(){start=milliseconds();waiting=false;}
 int64_t elapsed()const{return std::max<int64_t>(0,milliseconds()-start.load(std::memory_order_relaxed));}
};
struct PV {
 Move line[HEIGHT+4];int n=0;
 void pair(Move first,const PV& tail){
    line[0]=first;
    int len=std::min(tail.n,HEIGHT-1);
    memcpy(line+1,tail.line,len*sizeof(Move));n=len+1;
 }
};
struct RootLine {
 Move move{};int score=-Infinity,depth=0,mean=Unseen;
 U64 spent=0;PV pv{};
};
struct Answer{
 Move best{},ponder{};int score=0,depth=0,seldepth=0;
 U64 nodes=0,hits=0;
 PV pv{};
};
struct Worker;
class Engine {
 public:
 Options opts;Table tt;TB tables;
 std::vector<std::unique_ptr<Worker>> pool;
 Gate gate;
 Engine();
 ~Engine();
 void staff(int);
 void clear();
 void cancel(){gate.halt.store(true,std::memory_order_relaxed);}
 void prepare(const Limits& lim,int turn);
 Answer run(const Game&,const Limits&,Reporter report);
};
}

