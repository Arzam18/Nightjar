// Conditional log-linear model over possible quiet moves. Each position
// contributes one target, independent of the number of alternatives.
// No fitting on Engine Arena data or on the evaluation/test shards.
#include "history.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <filesystem>
#include <random>
namespace fs=std::filesystem;
using namespace nightjar;
using namespace compass;
struct Metrics{
 long long seen=0,one=0,five=0,branches=0,margin=0;
 double ce=0,uniform=0;
 void print(const char* name)const{
   std::cout<<std::fixed<<std::setprecision(5)<<name<<" samples="<<seen<<" NLL="<<ce/seen
    <<" chance="<<uniform/seen<<" first="<<double(one)/seen<<" first5="<<double(five)/seen
    <<" avg_rank="<<double(margin)/seen<<" mean_moves="<<double(branches)/seen<<std::endl;
 }
};
struct Fit{
 float w[Count]={},g[Count]={},rms[Count]={};int mark[Count]={},stamp=0;
 std::mt19937 rng{910107};
 long long fitted=0;
 void observe(const Board& b,Move target,bool learn,Metrics& stats){
   Threats attacks;attacks.build(b,b.stm^1);Map ctx;ctx.make(b);
   Moves list;b.generate<false,true>(list);
   if(list.size<2)return;
   Pattern codes[MAX_MOVES]; float logits[MAX_MOVES];
   int label=-1;float best=-1.e5f;
   for(int i=0;i<list.size;++i){
     Move m=list.moves[i];if(m==target)label=i;
     auto& p=codes[i];p=ctx.pattern(b,m,attacks);
     float s=0;
     for(int k:p){if(k>=Count)throw std::runtime_error("feature");s+=w[k];}
     logits[i]=s;best=std::max(s,best);
   }
   if(label<0)throw std::runtime_error("observed quiet not generated "+b.fen()+" "+target.text());
   float sum=0,truth=logits[label];int rank=1;
   for(int i=0;i<list.size;++i){
     rank+=int(logits[i]>truth||(logits[i]==truth&&i<label));
     logits[i]=std::exp(logits[i]-best);sum+=logits[i];
   }
   stats.one+=rank==1;stats.five+=rank<=5;stats.seen++;stats.branches+=list.size;stats.margin+=rank;
   stats.ce+=best+std::log(sum)-truth;stats.uniform+=std::log(float(list.size));
   if(!learn)return;
   ++stamp;
   int changed[9*MAX_MOVES],n=0;
   const float inv=1.f/sum;
   for(int i=0;i<list.size;++i){
      const float err=(i==label?1.f:0.f)-logits[i]*inv;
      for(int index:codes[i]){
         if(mark[index]!=stamp){mark[index]=stamp;g[index]=0;changed[n++]=index;}
         g[index]+=err;
      }
   }
   const float lr=.185f;
   for(int i=0;i<n;i++){
      int ix=changed[i];
      float delta=g[ix]-.00008f*w[ix];
      rms[ix]+=delta*delta;
      w[ix]=std::clamp(w[ix]+delta*(lr/std::sqrt(5.f+rms[ix])),-6.f,6.f);
   }
   fitted++;
 }
 static Board initial(const U8* p){
    Board b{};std::memset(b.sq,NONE,64);
    U64 occ;memcpy(&occ,p,8);
    if(count(occ)>32)throw std::runtime_error("men");
    int j=0;U64 rights=0;
    for(U64 m=occ;m;){
       int s=pop(m),v=(p[8+j/2]>>((j&1)*4))&15;++j;
       int kind=v&7;if(kind>6)throw std::runtime_error("invalid piece");
       if(kind==6)rights|=bit(s);
       b.place(makePC(v>>3,kind==6?R:kind),s);
    }
    for(U64 m=rights;m;){
      int s=pop(m),c=color(b.sq[s]),i=c*2+int(s<b.ks[c]);
      b.rights|=U8(1<<i);b.castleRook[i]=U8(s);b.hash^=masks::castleKeys[i][file(s)];
    }
    b.stm=p[24]>>7;b.ep=64;b.half=p[25];b.full=1;
    if(b.stm)b.hash^=masks::turn;
    int ep=p[24]&127;
    if(ep<64&&b.epPossible(ep,b.stm)){b.ep=U8(ep);b.hash^=masks::epFile[file(ep)];}
    b.checkers=b.attackers(b.ks[b.stm],b.occ(),b.stm^1);
    return b;
 }
 void feed(const fs::path& path,bool learn,int cap,Metrics& metric){
    std::string stem=path.stem().string();
    if(learn==(stem=="c96_00"||stem=="cb27_06"||stem=="d90_17"))throw std::runtime_error("incorrect split");
    std::vector<U8> raw(fs::file_size(path));std::ifstream in(path,std::ios::binary);
    if(!in.read((char*)raw.data(),raw.size()))throw std::runtime_error("data read");
    std::size_t skip=0;long long count0=metric.seen;
    while(skip+32<=raw.size()&&metric.seen<count0+cap){
       Board b=initial(raw.data()+skip);skip+=32;int ply=0;
       for(;;){
         if(skip+4>raw.size())throw std::runtime_error("truncated");
         U16 u;I16 v;std::memcpy(&u,&raw[skip],2);std::memcpy(&v,&raw[skip+2],2);skip+=4;
         if(!u)break;
         int kind=u>>14,from=u&63,to=(u>>6)&63;
         Move m(from,to,kind==2?CASTLE:kind==1?EP:kind==3?PROMOTE_N+((u>>12)&3):NORMAL);
         if(b.sq[from]>=12||color(b.sq[from])!=b.stm)throw std::runtime_error("move encoding");
         Board child;Shift d;if(!b.play(m,child,d))throw std::runtime_error("illegal move");
         if(ply>=7&&!b.noisy(m)&&!b.checked()&&count(b.occ())>=5&&std::abs(int(v))<1850&&b.half<72&&rng()%3==0)
           observe(b,m,learn,metric);
         b=child;ply++;
       }
    }
    if(metric.seen==count0)throw std::runtime_error("no examples");
 }
 void publish(const fs::path& dest){
   if(fs::exists(dest))throw std::runtime_error("file exists");
   std::ofstream o(dest);
   o<<"// Nightjar quiet-move policy from "<<fitted<<" positions. See lab/train/compass.cpp.\n";
   o<<"alignas(64) inline constexpr I16 points[Count] = {\n";
   for(int i=0;i<Count;i++){
     int p=std::lround(1240.f*w[i]);o<<p<<',';if((i&15)==15)o<<'\n';
     w[i]=float(p)/1240.f;
   }
   o<<"};\n";o.close();if(!o)throw std::runtime_error("write");
 }
};
int main(int argc,char** argv)try{
 if(argc<4)return 2;
 masks::init();Fit model;
 Metrics learn,test;
 for(int i=3;i<argc;++i){
    auto cutoff=std::getenv("NIGHTJAR_UNTIL");
    if(cutoff&&std::time(nullptr)>=std::stoll(cutoff))throw std::runtime_error("window closed");
    if(fs::exists("net/PAUSE"))throw std::runtime_error("user pause");
    model.feed(argv[i],true,std::stoi(argv[2]),learn);
    learn.print(argv[i]);
 }
 model.publish(argv[1]);
 for(auto file:{"data/c96_00.vf","data/cb27_06.vf","data/d90_17.vf"})model.feed(file,false,100000,test);
 test.print("holdout");
 return 0;
}catch(std::exception const& e){std::cerr<<e.what()<<std::endl;return 1;}
