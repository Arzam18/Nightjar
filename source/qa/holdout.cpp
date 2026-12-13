// Test position records outside the subset used to choose each checkpoint.
// This measures prediction quality and consists of sampled positions, not Elo.
#include "eval.hpp"
#include <cstdio>
#include <fstream>
#include <cmath>
#include <iostream>
#include <iomanip>
using namespace nightjar;
struct Row{
 U64 occ,pieces[2];I16 label;U8 outcome,wk,bk,count,ply,rule;
};
static_assert(sizeof(Row)==32);
struct Totals {
 int64_t n=0;double score=0,game=0,mix=0,bias=0,crossentropy=0,absolute=0;
 void add(double v,double lab,double w){
    double y=.80*lab+.20*w;
    double error=v-lab;
    score+=error*error;game+=(v-w)*(v-w);
    mix+=(v-y)*(v-y);bias+=error;absolute+=std::abs(error);
    v=std::clamp(v,1.e-9,1.-1.e-9);
    crossentropy-=w*std::log(v)+(1-w)*std::log(1-v);++n;
 }
 void output(const char* group){
  if(n)std::cout<<group<<','<<n<<','<<std::fixed<<std::setprecision(9)<<score/n<<','<<game/n<<','<<mix/n<<','<<absolute/n<<','<<bias/n<<','<<crossentropy/n<<"\n";
 }
};
int main(int argc,char**argv){
 masks::init();std::string reason;
 if(argc<2||!nn::load(argv[1],reason)){std::cerr<<reason;return 2;}
 auto evaluator=std::make_unique<nn::Accumulators>();evaluator->clear();
 Totals combined,stages[3],nearEven;
 std::cout<<"group,positions,label_mse,outcome_mse,mixed_mse,mae,bias,log_loss\n";
#ifdef NJ_OWN_TEST
 // Private experimental comparison. The trainer read just the first
 // 32,768 records of each retained file when choosing checkpoints.
 constexpr int rows=32768;
 const std::string source="data/own/meridian/";
 for(auto name:{"seed-0","seed-1","seed-2","next-0","next-1","next-2"}){
#else
 constexpr int rows=131072;
 const std::string source="data/packed/";
 for(auto name:{"c96_00","cb27_06","d90_17"}){
#endif
    std::ifstream file(source+name+".nj",std::ios::binary);
    file.seekg(rows*sizeof(Row));
    Totals subset;
    for(int r=0;r<rows;r++){
      Row row{};
      if(!file.read((char*)&row,sizeof row)||row.count!=count(row.occ)||row.count>32||row.count<3)return 3;
      Board b{};std::memset(b.sq,NONE,sizeof b.sq);b.stm=row.outcome>>2;
      int p=0;
      for(U64 occ=row.occ;occ;){
        int pc=int((row.pieces[p>>4]>>(4*(p%16)))&15);if(pc>=12)return 4;
        b.place(pc,pop(occ));++p;
      }
      if(b.ks[0]!=row.wk||b.ks[1]!=row.bk||b.stm>1)return 5;
      evaluator->stack[0].set(b,true);
      double scaled=double(evaluator->evaluate(0,b))/nn::denominator;
      double pred=1/(1+std::exp(-scaled)),label=1/(1+std::exp(-row.label/400.)),outcome=(row.outcome&3)*.5;
      combined.add(pred,label,outcome);subset.add(pred,label,outcome);
      stages[row.count>24?0:row.count>12?1:2].add(pred,label,outcome);
      if(std::abs(row.label)<160)nearEven.add(pred,label,outcome);
    }
    subset.output(name);
 }
 stages[0].output("25-32 men");stages[1].output("13-24 men");stages[2].output("4-12 men");
 nearEven.output("near equal labels");combined.output("all");
}
