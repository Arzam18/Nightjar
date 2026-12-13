// Generate the five-man locked-pawn region using only Nightjar's own four-man file.
// Each slice has fixed pawns, a fixed material class, and both sides to move.
#include "locks.hpp"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <vector>
#include <ctime>
#include <cstdlib>
#include <stdexcept>
using namespace nightjar;
namespace fs=std::filesystem;
using quartet::Result;
static void check(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
static bool stop(){
 const char* deadline=std::getenv("NIGHTJAR_UNTIL");
 return fs::exists("net/PAUSE")||(deadline&&std::time(nullptr)>=std::stoll(deadline));
}
static std::vector<U8> readfile(const fs::path& path,int n){
 check(fs::file_size(path)==size_t(n),"bad input length");
 std::vector<U8> buf(n);std::ifstream in(path,std::ios::binary);
 check(bool(in.read((char*)buf.data(),n)),"input read failed");return buf;
}
static bool decode5(int group,int i,Board& b){
 const int a=i&63,d=i>>6&63,p=i>>12&63,turn=i>>18;
 const int kind=group/20+1,x=(group%20/4+1)*8+group%4;
 const U64 occ=bit(a)|bit(d)|bit(p)|bit(x)|bit(x+8);
 if(count(occ)!=5||(masks::king[a]&bit(d)))return false;
 b=Board{};std::memset(b.sq,NONE,64);b.ep=64;b.stm=U8(turn);
 b.place(K,a);b.place(K+6,d);b.place(kind,p);b.place(P,x);b.place(P+6,x+8);
 if(turn)b.hash^=masks::turn;
 if(b.danger(b.ks[turn^1],occ,turn))return false;
 b.checkers=b.attackers(b.ks[turn],occ,turn^1);
 check(locks::applies(b)&&locks::address(b)==group*locks::Slice+i,"address mismatch");return true;
}
static int smaller(const Board& b,const std::vector<U8>& data){
 check(count(b.occ())==4&&b.ep==64&&!b.half&&!b.rights,"unexpected exit");
 return quartet::unpack(data.data(),quartet::address(b));
}
#ifndef NIGHTJAR_LOCK_TEST
struct Pred {int id,next;};
static std::vector<Result> solve(int group,const std::vector<U8>& four){
 constexpr int n=locks::Slice;constexpr Result unset=-126;
 std::vector<Result> z(n,unset);
 std::vector<int> head(n,-1);std::vector<Pred> links;links.reserve(size_t(n)*12);
 std::vector<U8> safe(n);std::array<std::vector<int>,101> todo;
 for(int id=0;id<n;id++){
   Board b;if(!decode5(group,id,b))continue;
   Moves moves;b.all(moves);bool win=false;int legal=0,other=0;
   for(Move m:moves){
     Board v;Shift diff;if(!b.play(m,v,diff))continue;
     ++legal;
     if(!v.half){
        const int child=smaller(v,four);
        if(child<0){win=true;break;}
        if(child==0)++other;
     }else{
        const int next=locks::address(v)-group*n;
        check(locks::applies(v)&&unsigned(next)<n,"slice invariant");
        const int tail=int(links.size());links.push_back({id,head[next]});head[next]=tail;++other;
     }
   }
   check(other<255,"reply count");safe[id]=U8(other);
   if(win){z[id]=1;todo[1].push_back(id);}
   else if(!legal){
     z[id]=b.checked()?quartet::Checkmated:0;
     if(z[id])todo[0].push_back(id);
   }else if(!other){z[id]=-1;todo[1].push_back(id);}
 }
 for(int t=0;t<100;t++)for(int id:todo[t]){
    for(int e=head[id];e!=-1;e=links[e].next){
       int u=links[e].id;if(z[u]!=unset)continue;
       if(z[id]<0){z[u]=Result(t+1);todo[t+1].push_back(u);}
       else{
          check(safe[u]>0,"inconsistent number of escapes");
          if(--safe[u]==0){z[u]=Result(-1-t);todo[t+1].push_back(u);}
       }
    }
 }
 // The residual positions include drawn cycles and intervals which cannot
 // reach a capture or mate by the fifty-move limit. Invalid slots are unused.
 for(auto& x:z)if(x==unset)x=0;
 return z;
}
int main(int argc,char**argv)try{
 check(argc==3,"locks <Quartet.bin> <Locks.bin>");masks::init();
 auto four=readfile(argv[1],66777438);
 fs::path path=argv[2];check(!fs::exists(path),"destination exists");
 auto temp=path;temp+=".building";
 auto size=fs::exists(temp)?fs::file_size(temp):0;check(size<=locks::Bytes,"bad partial");
 if(size%locks::Slice)fs::resize_file(temp,size/locks::Slice*locks::Slice);
 for(int i=int(size/locks::Slice);i<locks::Groups;i++){
   if(stop())throw std::runtime_error("paused before slice");
   auto data=solve(i,four);
   std::ofstream file(temp,std::ios::binary|std::ios::app);
   file.write((char*)data.data(),data.size());file.close();check(bool(file),"output failure");
   if(i%5==4)std::cout<<"Completed locked-pawn slices "<<i+1<<"/"<<locks::Groups<<std::endl;
 }
 check(fs::file_size(temp)==locks::Bytes,"wrong final length");fs::rename(temp,path);
 std::cout<<"Complete "<<locks::Bytes<<" entries"<<std::endl;return 0;
}catch(std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
#endif
