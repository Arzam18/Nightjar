// Nightjar data preparation. Converts a stream of viriformat games to 32-byte samples.
// Position labels are from the game BEFORE the recorded move, signed for the mover.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <immintrin.h>
namespace fs=std::filesystem;
using U=uint64_t;
using namespace std;
constexpr U one(int s){return U(1)<<s;}
int pop(U &m){int s=countr_zero(m); m&=m-1;return s;}
struct Datum{
 U occ,pc[2];
 int16_t score;
 uint8_t target,wk,bk,count,ply,rule;
};
static_assert(sizeof(Datum)==32);
U leap[64][4],rays[64][8];
constexpr int df[]={1,-1,0,0,1,-1,1,-1},dr[]={0,0,1,-1,1,-1,-1,1};
void init(){
 for(int s=0;s<64;s++)for(int t=0;t<64;t++){
  int x=t%8-s%8,y=t/8-s/8;
  if(abs(x)==1&&abs(y)==1)leap[s][y>0]|=one(t);
  if(abs(x*y)==2)leap[s][2]|=one(t);
  if(max(abs(x),abs(y))==1)leap[s][3]|=one(t);
  for(int d=0;d<8;d++)for(int k=1;k<=7;k++)if(x==k*df[d]&&y==k*dr[d])rays[s][d]|=one(t);
 }
}
struct Board {
 uint8_t p[64],king[2];U all,bb[12];int turn,half;
 void add(int s,int pc){
  p[s]=pc;all|=one(s);bb[pc]|=one(s);if(pc%6==5)king[pc/6]=s;
 }
 void del(int s){if(p[s]>=12)throw runtime_error("no piece");all^=one(s);bb[p[s]]^=one(s);p[s]=12;}
 void start(const uint8_t* c){
  memset(this,0,sizeof(*this));memset(p,12,sizeof(p));
  U mask; memcpy(&mask,c,8);int j=0;
  if(popcount(mask)>32)throw runtime_error("piece count");
  while(mask){
   int pc=(c[8+j/2]>>(4*(j&1)))&15; j++;
   int type=pc&7;
   if(type==7)throw runtime_error("bad piece");
   add(pop(mask),6*(pc>>3)+(type==6?3:type));
  }
  turn=c[24]>>7;half=c[25];
  if(popcount(bb[5])!=1||popcount(bb[11])!=1)throw runtime_error("king");
 }
 bool checked() const {
  int s=king[turn],b=6*(turn^1);
  if((leap[s][turn^1]&bb[b])|(leap[s][2]&bb[b+1])|(leap[s][3]&bb[b+5]))return true;
  for(int d=0;d<8;d++){
   U m=rays[s][d]&all, attackers=bb[b+4]|bb[b+3-(d>=4)];
   if(!(m&attackers))continue;
   int t=dr[d]*8+df[d]>0?countr_zero(m):63-countl_zero(m);
   if(attackers&one(t))return true;
  }return false;
 }
 void play(uint16_t m){
  int a=m&63,b=m>>6&63,flag=m>>14,pc=p[a],camp=turn*6;
  if(pc>=12||pc/6!=turn)throw runtime_error("invalid source");
  half++;
  if(pc==camp||p[b]!=12)half=0;
  del(a);
  if(flag==2){
   if(p[b]!=camp+3||pc!=camp+5)throw runtime_error("invalid castling");
   del(b);int home=turn*56;add(home+(b>a?6:2),pc);add(home+(b>a?5:3),camp+3);
  }else{
   if(flag==1){int hit=b^8;if(p[hit]!=6-camp)throw runtime_error("invalid ep");del(hit);}
   if(p[b]!=12){
    if(p[b]/6==turn||p[b]%6==5)throw runtime_error("invalid capture");
    del(b);
   }
   if(flag==3)pc=camp+1+(m>>12&3);
   add(b,pc);
  }
  turn^=1;
 }
 Datum sample(int value,int result,int ply)const{
  Datum d{};d.occ=all;
  U m=all;int k=0;
  while(m){int s=pop(m);d.pc[k>>4]|=U(p[s])<<(4*(k&15));k++;}
  d.score=turn?-value:value;d.target=turn?((2-result)|4):result;
  d.wk=king[0];d.bk=king[1];d.count=k;d.ply=min(255,ply);d.rule=half;
  return d;
 }
};
#ifndef NJ_IMPORT_ROW
int main(int argc,char**argv){
 if(argc<2)return 2;
 init();fs::create_directories("data/packed");
 for(int f=1;f<argc;f++){
  auto begin=chrono::steady_clock::now();fs::path path=argv[f];
  string name=path.stem().string();
  auto dest=fs::path("data/packed")/(name+".nj");
  if(fs::exists(dest))continue;
  ifstream in(path,ios::binary);if(!in){fprintf(stderr,"Missing %s\n",argv[f]);return 1;}
  vector<uint8_t> input(fs::file_size(path));in.read((char*)input.data(),input.size());if(!in)return 2;
  vector<Datum> examples;examples.reserve(input.size()/6);
  uint32_t seed=20261211;for(auto c:name)seed=seed*313+c;
  mt19937 rng(seed);
  int games=0,plies=0,results[3]={},phase[8]={},classified[3]={},valid[3]={};
  double labelSum=0,loss=0,cp=0;size_t offset=0;
  Board pos;
  try{
   while(offset<input.size()){
    if(offset+32>input.size())throw runtime_error("header truncated");
    const auto* h=&input[offset];pos.start(h);offset+=32;
    const int result=h[30];if(result>2)throw runtime_error("bad result");
    results[result]++;games++;
    int ply=0;
    for(;;){
     if(offset+4>input.size())throw runtime_error("truncated move");
     uint16_t m;int16_t v;
     memcpy(&m,&input[offset],2);memcpy(&v,&input[offset+2],2);offset+=4;
     if(m==0){if(v)throw runtime_error("bad terminator");break;}
     int target=m>>6&63,kind=m>>14;
     // Filter tactical labels and early random positions, preserve quiet promotions' aftermath.
     bool quiet=kind==2||(kind==0&&pos.p[target]==12);
     int n=popcount(pos.all),stage=(n-2)/4;
     if(ply>=7&&v!=32767&&abs(int(v))<10000&&quiet&&pos.half<74&&!pos.checked()&&n>=4){
      int keep=n<=5?28:n<=7?43:n<=10?72:100;
      if(abs(int(v))>2250)keep=keep*3/4;
      if(keep==100||int(rng()%100)<keep){
        examples.push_back(pos.sample(v,result,ply));
        phase[stage]++;
        const double lab=1/(1+exp(-v/400.0)),truth=result*.5;
        labelSum+=lab;loss+=(lab-truth)*(lab-truth);cp+=abs(int(v));
        int group=v>350?2:v< -350?0:1;
        classified[group]++;valid[group]+=result;
      }
     }
     pos.play(m);ply++;plies++;
    }
   }
  }catch(const exception& e){fprintf(stderr,"%s offset=%zu game=%d ply=%d: %s\n",name.c_str(),offset,games,plies,e.what());return 3;}
  if(examples.empty())return 4;
  shuffle(examples.begin(),examples.end(),rng);
  auto temp=dest;temp+=".tmp";
  ofstream out(temp,ios::binary);out.write((char*)examples.data(),examples.size()*sizeof(Datum));out.close();
  if(!out)return 5;fs::rename(temp,dest);
  double total=examples.size();
  printf("%s games=%d moves=%d samples=%zu WDL=%d/%d/%d mean=%.4f rmse=%.4f absCP=%.1f actualScores=%.3f/%.3f/%.3f bins=",name.c_str(),games,plies,examples.size(),results[2],results[1],results[0],labelSum/total,sqrt(loss/total),cp/total,.5*valid[0]/classified[0],.5*valid[1]/classified[1],.5*valid[2]/classified[2]);
  for(int i=0;i<8;i++)printf("%s%d",i?",":"",phase[i]);printf(" seconds=%.2f\n",chrono::duration<double>(chrono::steady_clock::now()-begin).count());fflush(stdout);
 }
}
#endif
