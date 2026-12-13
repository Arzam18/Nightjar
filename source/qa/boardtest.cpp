#include "board.hpp"
#include <iostream>
#include <set>
#include <chrono>
using namespace nightjar;
using namespace std;
int main(){
 masks::init(); Board b,to; Shift d;
 for(string s;getline(cin,s);){
   string mode,fen;istringstream input(s);
   int depth;input>>mode>>depth;getline(input,fen);
   if(!b.set(fen)){cout<<"invalid\n"<<flush;continue;}
   if(mode=="list"){
     Moves m,n;b.all(m);b.generate<true,false>(n);b.generate<false,true>(n);
     set<U16> keys;
     if(n.size!=m.size){cout<<"count mismatch\n";return 2;}
     for(auto v:n)keys.emplace(v.x);
     for(auto v:m){
       if(!b.pseudo(v)||!keys.erase(v.x)){cerr<<"generation error "<<b.fen(true)<<" "<<v.text(true)<<endl;return 3;}
       if(b.play(v,to,d)){
         Board t;
         if(!t.set(to.fen(true))||to.hash!=t.hash||to.pawnKey!=t.pawnKey||
             to.nonPawn[0]!=t.nonPawn[0]||to.nonPawn[1]!=t.nonPawn[1]||to.lightKey!=t.lightKey||to.heavyKey!=t.heavyKey||
             to.checkers!=t.checkers||memcmp(to.bb,t.bb,sizeof(t.bb))){cerr<<"state error "<<b.fen(true)<<" "<<v.text(true)<<" "<<to.fen(true)<<endl;return 4;}
         cout<<v.text(depth!=0)<<' ';
       }
     }
     cout<<endl;
   }else cout<<perft(b,depth)<<endl;
 }
}
