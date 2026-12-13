// Nightjar | build a new exact four-man distance-to-progress table.
// No table or move data supplied by another chess program. Requires only
// Nightjar's own three-man retrograde tables and its legal move generator.
// Verification via a separately compiled program is a read-only pass.
#include "quartet.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <ctime>
#include <cstdlib>
#include <iomanip>
#include <numeric>
using namespace nightjar;
using namespace nightjar::quartet;
namespace fs=std::filesystem;
namespace {
fs::path root="net/four";
std::array<std::vector<Result>,30> tables;
constexpr int missing=-126;
void require(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
bool interrupted(){
 auto t=std::getenv("NIGHTJAR_UNTIL");
 return (t&&std::time(nullptr)>=std::stoll(t))||fs::exists("net/PAUSE")||fs::exists(root/"PAUSE");
}
std::string title(const Class& spec){
 return std::string("K")+SYMBOL[spec.a]+(spec.split?"vK":"")+SYMBOL[spec.b]+(spec.split?"":"vK");
}
fs::path fileOf(const Class& spec){return root/(title(spec)+".q4");}
bool decode(const Class& spec,int id,Board& b){
 int wk,bk=id&63,p,q,t;
 if(spec.pawns()==0){
    int v=id>>18;t=v/10;v%=10;
    static constexpr int triangle[10]={0,8,9,16,17,18,24,25,26,27};
    wk=triangle[v];p=id>>12&63;q=id>>6&63;
    if(!spec.split&&spec.a==spec.b&&p>q)return false;
 }else{
    wk=id>>6&63;
    if(spec.pawns()==1){
       t=id>>20&1;p=(6-(id>>21))*8+(id>>12&3);q=id>>14&63;
    }else{
       int group=id>>18;t=id>>17&1;
       p=(6-group/6)*8+(id>>12&3);q=(spec.split?group%6+1:6-group%6)*8+(id>>14&7);
    }
 }
 if(wk==bk||p==q||p==wk||p==bk||q==wk||q==bk||(bit(wk)&masks::king[bk]))return false;
 b=Board{};std::memset(b.sq,NONE,64);b.stm=U8(t);b.ep=64;
 b.place(K,wk);b.place(K+6,bk);b.place(spec.a,p);b.place(spec.other(),q);
 if(t)b.hash^=masks::turn;
 if(b.danger(b.ks[t^1],b.occ(),t))return false;
 const Code key=address(b);
 if(key.index!=id&&spec.pawns()==2&&!spec.split)return false;
 require(key.kind==spec.kind&&key.index==id,"noncanonical sample");
 b.checkers=b.attackers(b.ks[t],b.occ(),t^1);
 return true;
}
int readKnown(const Board& b){
 Code c=address(b);
 if(unsigned(c.index)>=tables[c.kind].size()||tables[c.kind][c.index]==missing){
    std::cerr<<b.fen()<<" dependency "<<title(Class(c.kind))<<" index "<<c.index<<std::endl;
    throw std::runtime_error("dependency not ready");
 }
 return includingEp(b,tables[c.kind][c.index]);
}
void restore(const Class& spec){
 auto& slices=tables[spec.kind];auto f=fileOf(spec);
 require(fs::file_size(f)==spec.size(),"partial table");
 slices.resize(spec.size());
 std::ifstream in(f,std::ios::binary);
 require(bool(in.read((char*)slices.data(),slices.size())),"bad file");
}
#ifndef NJ_COMPARE
struct Link{int from,next;};
void generate(const Class& spec){
 int step=spec.fringe();auto& t=tables[spec.kind];
 t.assign(spec.size(),missing);
 int done=0;
 auto work=fileOf(spec);work+=".part";
 if(fs::exists(work)){
   done=int(fs::file_size(work)/step);
   require(done<=spec.groups(),"unexpected checkpoint size");
   fs::resize_file(work,static_cast<uintmax_t>(done)*step);
   if(done){
      std::ifstream in(work,std::ios::binary);
      require(bool(in.read((char*)t.data(),size_t(done)*step)),"bad checkpoint");
   }
 }
 auto start=std::chrono::steady_clock::now();long long linksTotal=0;
 std::vector<Link> reverse;
 reverse.reserve(size_t(step)*(spec.pawns()==0?13:spec.pawns()==1?10:6));
 for(int group=done;group<spec.groups();group++){
   if(interrupted())throw std::runtime_error("stopped at a complete rank group");
   const int base=group*step;auto result=t.data()+base;
   std::vector<int> head(step,-1);std::vector<unsigned char> escapes(step);
   std::array<std::vector<int>,101> worklist;
   reverse.clear();
   for(int i=0;i<step;i++){
      Board b;if(!decode(spec,i+base,b))continue;
      Moves moves;b.all(moves);bool win=false;
      int replies=0,left=0;
      for(Move m:moves){
        Board next;Shift d;if(!b.play(m,next,d))continue;
        replies++;
        if(next.half==0){
          // Captures reach a three-man ending. Pushes without capture
          // either promote or advance the rank-group partial order.
          int outcome=count(next.occ())<4?three(next):polarity(readKnown(next));
          if(outcome<0){win=true;break;}
          if(outcome==0)left++;
        }else{
          Code key=address(next);int dst=key.index-base;
          require(key.kind==spec.kind&&unsigned(dst)<unsigned(step),"off-rank edge");
          int edge=int(reverse.size());
          reverse.push_back({i,head[dst]});head[dst]=edge;++left;
        }
      }
      require(left<255,"reply overflow");
      escapes[i]=U8(left);
      if(win){result[i]=1;worklist[1].push_back(i);}
      else if(!replies){
        if(b.checked()){result[i]=Checkmated;worklist[0].push_back(i);}
        else result[i]=0;
      }else if(!left){result[i]=-1;worklist[1].push_back(i);}
   }
   // A winning side selects the earliest win. A losing side can force
   // the latest loss. Any unclassified region is a draw, including cycles.
   for(int d=0;d<100;d++)for(int id:worklist[d]){
      bool losing=result[id]<0;
      for(int link=head[id];link!=-1;link=reverse[link].next){
         int from=reverse[link].from;
         if(result[from]!=missing)continue;
         if(losing){
            result[from]=Result(d+1);worklist[d+1].push_back(from);
         }else{
           require(escapes[from]>0,"broken predecessors");
           if(--escapes[from]==0){result[from]=Result(-1-d);worklist[d+1].push_back(from);}
         }
      }
   }
   for(int i=0;i<step;i++)if(result[i]==missing)result[i]=0;
   std::ofstream out(work,std::ios::binary|std::ios::app);
   out.write((char*)result,step);out.close();require(bool(out),"checkpoint write");
   linksTotal+=reverse.size();
 }
 require(fs::file_size(work)==t.size(),"table size");
 fs::rename(work,fileOf(spec));
 int longest=0,w=0,l=0;
 for(int x:t){longest=std::max(longest,distance(x));w+=x>0;l+=x<0;}
 std::cout<<title(spec)<<" W "<<w<<" L "<<l<<" longest "<<longest<<" edges "<<linksTotal<<" seconds "
   <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;
}
#endif
}


#ifndef NJ_COMPARE
int main(int argc,char**argv)try{
 masks::init();int limit=argc>1?std::atoi(argv[1]):30,played=0;
 for(int m=0;m<=2;m++)for(int j=0;j<30;j++){
   const Class k(j);if(k.pawns()!=m)continue;
   if(fs::exists(fileOf(k)))restore(k);else generate(k);
   if(++played>=limit)return 0;
 }
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
#endif

