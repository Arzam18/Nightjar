#include "search.hpp"
#ifdef NJ_QUARTET
#include "quartet_reader.hpp"
#ifdef NJ_LOCKS
#include "locks_reader.hpp"
#endif
#endif
#include <iostream>
#include <fstream>
#include <sstream>
#include <mutex>
#include <charconv>
#include <iomanip>
#include <cctype>
#include <map>
#include <random>
#ifdef _WIN32
#include <io.h>
#endif
#ifndef NJ_VERSION
#define NJ_VERSION "1.0"
#endif
namespace nightjar {
using namespace std;
const string title="Nightjar " NJ_VERSION;
mutex streamLock;
void send(const string& s){lock_guard<mutex> guard(streamLock);cout<<s<<endl;}
void note(const string& s){send("info string "+s);}
string lower(string s){for(char& c:s)c=char(tolower((unsigned char)c));return s;}
vector<string> split(const string& s){
  string v;istringstream f(s);vector<string> terms;
  while(f>>v)terms.push_back(v);
  return terms;
}
string join(const vector<string>& a,size_t i,size_t j){
  string s;
  for(;i<j&&i<a.size();i++){if(!s.empty())s+=" ";s+=a[i];}return s;
}
template<typename T>T number(const string& s,T fallback,T low,T high){
  T v{};auto p=from_chars(s.data(),s.data()+s.size(),v);
  if(p.ec!=errc()||p.ptr!=s.data()+s.size())return fallback;
  return clamp(v,low,high);
}
int num(const string& s,int fallback,int l,int h){return number<int>(s,fallback,l,h);}
class Console {
 Engine engine;Game game;thread run;
 void joinSearch(){
    if(run.joinable()){engine.cancel();run.join();}
 }
 void configure(const vector<string>& args){
   if(args.size()<3||lower(args[1])!="name")return;
   size_t stop=2;while(stop<args.size()&&lower(args[stop])!="value")++stop;
   string key=lower(join(args,2,stop)),v=join(args,stop+1,args.size());
   auto& o=engine.opts;
   bool on=(lower(v)=="true"||v=="1"||lower(v)=="on");
   try{
#if defined(NJ_CHALLENGE) && !defined(NJ_PARALLEL)
     if(key=="threads")engine.staff(1);
#else
     if(key=="threads")engine.staff(num(v,1,1,64));
#endif
     else if(key=="hash"){int n=num(v,64,1,8192);engine.tt.resize(n);o.hash=n;}
     else if(key=="clear hash")engine.clear();
     else if(key=="multipv")o.multi=num(v,1,1,64);
     else if(key=="move overhead")o.overhead=num(v,18,0,5000);
     else if(key=="ponder")o.ponder=on;
     else if(key=="uci_chess960")o.frc=on;
     else if(key=="syzygyprobelimit")o.syzygyLimit=num(v,6,0,7);
     else if(key=="syzygyprobedepth")o.syzygyDepth=num(v,2,1,64);
     else if(key=="syzygypath"){
        if(engine.tables.configure(v))note("Syzygy maximum "+to_string(engine.tables.largest)+" pieces");
        else note("No Syzygy tables found at the selected location");
        engine.clear();
     }else if(key=="evalfile"){
        string why;if(nn::load(v,why)){engine.clear();note("Network accepted");}else note(why+"; retained previous model");
     }
#ifdef NJ_EXPERIMENT
     else if(key=="recipe")o.recipe=num(v,o.recipe,0,32767);
     else if(key=="evalscale")o.scale=num(v,o.scale,48,250);
#endif
   }catch(const bad_alloc&){o.threads=int(engine.pool.size());note("Memory allocation failed; retained available settings");}
 }
 void welcome(){
    send("id name "+title);
    send("id author Astra (OpenAI Codex)");
    send("option name Hash type spin default 64 min 1 max 8192");
#if defined(NJ_CHALLENGE) && !defined(NJ_PARALLEL)
    send("option name Threads type spin default 1 min 1 max 1");
#else
    send("option name Threads type spin default 1 min 1 max 64");
#endif
    send("option name Clear Hash type button");
    send("option name Ponder type check default false");
    send("option name MultiPV type spin default 1 min 1 max 64");
    send("option name Move Overhead type spin default 18 min 0 max 5000");
    send("option name UCI_Chess960 type check default false");
#ifndef NJ_CHALLENGE
    send("option name SyzygyPath type string default <empty>");
    send("option name SyzygyProbeLimit type spin default 6 min 0 max 7");
    send("option name SyzygyProbeDepth type spin default 2 min 1 max 64");
#endif
    send("option name EvalFile type string default <embedded>");
#ifdef NJ_EXPERIMENT
    send("option name Recipe type spin default "+to_string(engine.opts.recipe)+" min 0 max 32767");
    send("option name EvalScale type spin default 108 min 48 max 250");
#endif
    send("uciok");
 }
 bool position(const vector<string>& args){
   if(args.size()<2)return false;
   size_t i=2;Board b;
   if(args[1]=="startpos"){if(!b.set(START))return false;}
   else if(args[1]=="fen"){
      while(i<args.size()&&args[i]!="moves")++i;
      if(!b.set(join(args,2,i)))return false;
   }else return false;
   Game fresh;fresh.start(b);
   if(i<args.size()&&args[i]=="moves")++i;
   while(i<args.size())if(!fresh.append(args[i++],engine.opts.frc))return false;
   game=std::move(fresh);return true;
 }
 void nodesTest(int depth){
    const Board& b=game.pos;int64_t start=milliseconds();
    Moves all;b.all(all);Shift d;Board next;U64 total=0;
    if(depth==0)total=1;
    else for(Move m:all)if(b.play(m,next,d)){
       auto n=perft(next,depth-1);total+=n;
       send(m.text(engine.opts.frc)+": "+to_string(n));
    }
    send("Nodes searched: "+to_string(total));
    note("perft elapsed "+to_string(milliseconds()-start)+" ms");
 }
 void go(const vector<string>& args){
    Limits l;
    for(size_t i=1;i<args.size();i++){
       auto& k=args[i];
       if(k=="infinite")l.infinite=true;
       else if(k=="ponder")l.ponder=true;
       else if(k=="searchmoves"){
          l.strict=true;
          while(i+1<args.size()&&args[i+1].size()>=4&&coord(args[i+1][0],args[i+1][1])){
             auto m=game.pos.parse(args[++i],engine.opts.frc);if(m)l.rootMoves.push_back(m);
          }
       }else if(i+1<args.size()){
          if(k=="nodes"){l.nodes=number<U64>(args[++i],1,1,UINT64_MAX/2);continue;}
          int v=num(args[i+1],0,0,2000000000);
          if(k=="depth")l.depth=clamp(v,1,HEIGHT-4);
          else if(k=="movetime")l.fixed=v;
          else if(k=="mate")l.mate=clamp(v,1,HEIGHT/2);
          else if(k=="wtime"||k=="btime")l.time[k[0]=='b']=v;
          else if(k=="winc"||k=="binc")l.increment[k[0]=='b']=v;
          else if(k=="movestogo")l.movestogo=v;
          else if(k=="perft"){nodesTest(min(v,10));return;}
          else continue;
          ++i;
       }
    }
    engine.prepare(l,game.pos.stm);
    run=thread([this,l]{
       Answer a=engine.run(game,l,send);
       while(!engine.gate.halt.load()&&(engine.gate.waiting.load()||l.infinite))
          this_thread::sleep_for(chrono::milliseconds(3));
       string line="bestmove "+a.best.text(engine.opts.frc);
       if(a.ponder&&engine.opts.ponder)line+=" ponder "+a.ponder.text(engine.opts.frc);
       send(line);
    });
 }
 public:
 Console(){Board b;b.set(START);game.start(b);}
 ~Console(){joinSearch();}
 void loop(){
  for(string line;getline(cin,line);){
    auto a=split(line);if(a.empty())continue;
    const auto& c=a[0];
    if(c=="stop"){joinSearch();continue;}
    if(c=="quit"){joinSearch();break;}
    if(c=="isready"){send("readyok");continue;}
    if(c=="uci"){welcome();continue;}
    if(c=="ponderhit"){engine.gate.ponderHit();continue;}
    if(c=="debug"||c=="register")continue;
    joinSearch();
    if(c=="ucinewgame")engine.clear();
    else if(c=="position"){if(!position(a))note("Position rejected; previous board retained");}
    else if(c=="setoption")configure(a);
    else if(c=="go")go(a);
    else if(c=="d"||c=="fen")note(game.pos.fen(engine.opts.frc));
    else if(c=="selftest")test();
    else if(c=="eval"){
       auto raw=nn::Accumulators::slow(game.pos);
       note("static cp "+to_string(nn::Accumulators::cp(raw,engine.opts.scale))+" (side to move), net step "+to_string(nn::header.step));
    }else if(c=="perft"&&a.size()>1)nodesTest(num(a[1],1,0,10));
    else if(c=="bench")bench(a.size()>1?num(a[1],9,1,28):9);
  }
 }
 void test(){
   // Intended to work without any optional tablebase directory.
   const auto check=[](bool ok,const char* error){if(!ok)throw std::runtime_error(error);};
   send(title+" | CPU self-test");
   note("Network "+std::string(nn::header.id,6)+", width "+to_string(nn::H)+", training step "+to_string(nn::header.step));
   const std::pair<string_view,U64> perfts[]={
     {START,197281},
     {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",4085603},
     {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",43238},
     {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",422333}};
   for(auto& pair:perfts){Board b;check(b.set(pair.first),"bad test position");check(perft(b,4)==pair.second,"legal move count failed");}
   note("Legal move counts passed");
   auto netTest=std::make_unique<nn::Accumulators>();netTest->clear();
   int n=0;std::mt19937 rng(9471);
   for(int trial=0;trial<24;++trial){
     Board board;check(board.set(START),"could not initialize board");
     netTest->stack[0].set(board,true);
     for(int ply=0;ply<96;++ply){
       if((rng()&3)!=0){
         int fast=netTest->evaluate(ply,board),reference=nn::Accumulators::slow(board);
         check(abs(int64_t(fast)-reference)<=(nn::header.id[5]=='1'?0:128),"incremental NNUE check failed");++n;
       }
       Board child;auto& state=netTest->stack[ply+1];
       if(!board.checked()&&rng()%19==0){board.pass(child);state.change.clear();}
       else{
         Moves choices;board.all(choices);
         std::shuffle(choices.begin(),choices.end(),rng);
         bool legal=false;
         for(Move m:choices)if(board.play(m,child,state.change)){legal=true;break;}
         if(!legal)break;
       }
       state.set(child);board=child;
     }
   }
   note(to_string(n)+" neural comparisons passed");
#ifdef NJ_QUARTET
   check(quartet::directoryOK(),"incorrect internal ending data");
#ifdef NJ_LOCKS
   check(locks::directoryOK(),"incorrect locked-pawn table size");
#endif
#endif
   Board pos;Game g;
   check(pos.set("7k/8/5KQ1/8/8/8/8/8 w - - 0 1"),"bad mate test");
   g.start(pos);Limits l;l.depth=3;engine.prepare(l,pos.stm);
   auto a=engine.run(g,l,{});
   check(a.best&&g.append(a.best.text(false),false)&&g.pos.checked()&&!anyLegal(g.pos),"mate search failed");
   check(pos.set("k7/P7/1K6/8/8/8/8/8 w - - 0 1"),"bad pawn test");
   g.start(pos);engine.prepare(l,pos.stm);a=engine.run(g,l,{});check(a.score==0,"rook pawn fortress failed");
   engine.clear();send("PASS Nightjar self-test");
 }
 void bench(int d){
  static constexpr string_view suite[]={
    START,"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "3r1rk1/pb3ppp/1pn1pn2/2b5/4P3/2P2NP1/PP3PBP/R1BR2K1 w - - 1 16",
    "3r2k1/pp3pp1/4p2p/8/3P2P1/1P3P2/P5KP/2R5 b - - 0 31",
    "8/5pk1/3b2p1/p6p/1p1NP2P/3K1P2/PP4P1/8 b - - 1 41",
    "r1bqk2r/ppp1bppp/2n1pn2/3p4/3P4/2NBPN2/PPP2PPP/R1BQK2R w KQkq - 3 6",
    "4r1k1/1pq2ppp/p1p5/8/3P1N2/1P4P1/P1Q2PBP/4R1K1 b - - 0 23",
    "8/8/2ppk2p/p7/P1P1KPPP/1P6/8/8 w - - 0 41"};
   engine.clear();U64 sum=0;int64_t start=milliseconds();
   for(auto fen:suite){
     Game g;Board pos;if(!pos.set(fen))throw runtime_error("bench position");g.start(pos);
     Limits l;l.depth=d;engine.prepare(l,pos.stm);
     Answer a=engine.run(g,l,{});sum+=a.nodes;
     send(a.best.text()+" cp "+to_string(a.score)+" nodes "+to_string(a.nodes));
   }
   int64_t elapsed=max<int64_t>(1,milliseconds()-start);
   send("Bench depth "+to_string(d)+" time "+to_string(elapsed)+" ms "+to_string(sum)+" nodes "+to_string(sum*1000/elapsed)+" nps");
 }
};
}
int main(int argc,char**argv)try{
 using namespace nightjar;
 std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
 masks::init();std::string reason,path;
 #ifdef NJ_EXTERNAL
 path="net/early.nnue";
 #endif
 int arg=1;
 if(argc>=3&&std::string(argv[1])=="--net"){path=argv[2];arg=3;}
 if(!nn::load(path,reason)){std::cerr<<reason<<std::endl;return 2;}
 Console session;
 if(arg<argc&&std::string(argv[arg])=="bench")session.bench(arg+1<argc?num(argv[arg+1],10,1,28):10);
 else if(arg<argc&&(std::string(argv[arg])=="--selftest"||std::string(argv[arg])=="selftest"))session.test();
 else if(arg<argc&&std::string(argv[arg])=="--version")send(title+" network "+to_string(nn::header.step));
 else {
#ifdef _WIN32
    if(_isatty(_fileno(stdin))){
       send(title+" | UCI chess engine");
       send("In Engine Arena, choose Add Engine and select this executable.");
       send("Console commands include uci, selftest, bench 12 and quit.");
    }
#endif
    session.loop();
 }
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 3;}

