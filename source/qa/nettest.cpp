#include "eval.hpp"
#include <fstream>
#include <random>
#include <iostream>
#include <cmath>
#if defined(NJ_HORIZON)
constexpr int tolerance=80;
#else
constexpr int tolerance=0;
#endif
using namespace nightjar;
struct Row{U64 occ,p[2];I16 score;U8 target,wk,bk,n,ply,rule;};
int main(int argc,char**argv){
 masks::init();std::string fail;
 if(argc<3||!nn::load(argv[1],fail)){std::cerr<<fail<<std::endl;return 2;}
 auto e=std::make_unique<nn::Accumulators>();e->clear();
 std::ifstream file(argv[2],std::ios::binary);
 static Row examples[4096];static float expected[4096][4];
 file.read((char*)examples,sizeof examples);file.read((char*)expected,sizeof expected);
 if(!file)return 3;
 double maxerr=0;int mismatch=0;
 for(int i=0;i<4096;++i){
   const Row& d=examples[i];Board b{};
   memset(b.sq,NONE,64);b.stm=d.target>>2;int j=0;
   for(U64 mask=d.occ;mask;){
     b.place((d.p[j/16]>>(4*(j%16)))&15,pop(mask));++j;
   }
   e->stack[0].set(b,true);
   int v=e->evaluate(0,b);
   if(std::abs(v-e->slow(b))>tolerance){std::cerr<<"scalar mismatch "<<i;return 4;}
   auto err=std::abs(double(v)/nn::denominator-expected[i][3]);
   maxerr=std::max(err,maxerr);mismatch+=err>.00025;
 }
 std::cout<<"Reference to x86 quantized max error (logits): "<<maxerr<<" above tolerance "<<mismatch<<std::endl;
 if(mismatch)return 5;
 std::mt19937 gen(3418);int tested=0,delayed=0;
 for(int game=0;game<400;game++){
   Board b;b.set(START);e->stack[0].set(b,true);
   for(int ply=0;ply<=126;ply++){
     if((gen()%5)<2){delayed++;}
     else{
       int v=e->evaluate(ply,b);
       if(std::abs(v-e->slow(b))>tolerance){std::cerr<<"incremental mismatch at "<<b.fen()<<std::endl;return 6;}
       tested++;
     }
     Board next;auto& f=e->stack[ply+1];
     if(!b.checked()&&gen()%15==0){b.pass(next);f.change.clear();}
     else{
       Moves list;b.all(list);std::shuffle(list.begin(),list.end(),gen);
       bool ok=false;for(Move m:list)if(b.play(m,next,f.change)){ok=true;break;}if(!ok)break;
     }
     f.set(next);b=next;
   }
 }
 std::cout<<"PASS incremental="<<tested<<" delayed frames="<<delayed<<std::endl;
 std::string f;
 while(std::getline(std::cin,f)){
   Board b;if(!b.set(f)){std::cout<<"invalid "<<f<<"\n";continue;}
   e->stack[0].set(b,true);int raw=e->evaluate(0,b);
   std::cout<<"logit "<<double(raw)/nn::denominator<<" cp "<<nn::Accumulators::cp(raw,120)<<" "<<b.fen()<<std::endl;
 }
}
