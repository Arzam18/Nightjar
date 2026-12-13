// Reconstruct Nightjar's own exact row order. Store a separate signed 16-bit
// look-ahead label alongside every retained training example. Never change a
// held-out label. No engine, search or evaluation runs during this pass.
#define NJ_IMPORT_ROW
#include "pack.cpp"
#include <limits>
struct Extended {Datum packed;int16_t future;};
inline double probability(int v){return 1./(1.+std::exp(-v/400.));}
inline void require(bool condition,const char* msg){if(!condition)throw runtime_error(msg);}
int main(int argc,char**argv)try{
 if(argc!=2)return 2;
 string stem=argv[1];require(stem.find_first_not_of("0123456789_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")==string::npos,"stem");
 require(stem!="c96_00"&&stem!="cb27_06"&&stem!="d90_17","validation shard");
 init();auto src=fs::path("data")/(stem+".vf");
 auto baseline=fs::path("data/packed")/(stem+".nj");
 auto dest=fs::path("data/future")/(stem+".f2");
 if(fs::exists(dest))throw runtime_error("already exists");
 vector<uint8_t> raw(fs::file_size(src));ifstream in(src,ios::binary);
 require(bool(in.read((char*)raw.data(),raw.size())),"read error");
 vector<Extended> records;records.reserve(fs::file_size(baseline)/32);
 uint32_t seed=20261211;for(char c:stem)seed=seed*313+c;
 mt19937 rng(seed);
 size_t offset=0;Board pos;
 long long games=0,changed=0;
 double distr[2]={},mae=0;
 vector<double> future;
 while(offset<raw.size()){
   require(offset+32<=raw.size(),"header truncated");auto h=raw.data()+offset;pos.start(h);
   int result=h[30];require(result<=2,"bad result");games++;offset+=32;
   size_t first=offset;int ply=0;
   for(;;){
     require(offset+4<=raw.size(),"truncated move");uint16_t m;memcpy(&m,&raw[offset],2);offset+=4;
     if(m==0)break;
     ply++;
   }
   future.resize(ply);double value=0.;bool initialized=false;
   // Scores in the source file are all from White's perspective. The
   // smoothing follows one real continuation, never crosses a game, never
   // includes its result and skips the unscored sentinel.
   for(int j=ply;j-->0;){
     int16_t cp;memcpy(&cp,&raw[first+4*j+2],2);
     if(cp==32767){future[j]=0.;continue;}
     double local=probability(cp);
     future[j]=initialized?.55*local+.45*value:local;
     value=initialized?.19*local+.81*value:local;initialized=true;
   }
   for(int j=0;j<ply;++j){
     uint16_t m;int16_t v;memcpy(&m,&raw[first+4*j],2);memcpy(&v,&raw[first+4*j+2],2);
     int target=m>>6&63,kind=m>>14;
     bool quiet=kind==2||(kind==0&&pos.p[target]==12);
     int n=popcount(pos.all);
     if(j>=7&&v!=32767&&abs(int(v))<10000&&quiet&&pos.half<74&&!pos.checked()&&n>=4){
       int keep=n<=5?28:n<=7?43:n<=10?72:100;
       if(abs(int(v))>2250)keep=keep*3/4;
       if(keep==100||int(rng()%100)<keep){
          const double x=clamp(future[j],1.e-10,1.-1.e-10);
          const int label=int(lround(400.*log(x/(1.-x))));
          double original=probability(v),truth=.5*result;
          distr[0]+=(original-truth)*(original-truth);
          distr[1]+=(x-truth)*(x-truth);
          mae+=abs(original-x);
          require(abs(label)<10000,"target bounds");
          changed+=label!=v;
          records.push_back({pos.sample(v,result,j),int16_t(pos.turn?-label:label)});
       }
     }
     pos.play(m);
   }
 }
 require(records.size()*32==fs::file_size(baseline),"changed position count");
 shuffle(records.begin(),records.end(),rng);
 ifstream compare(baseline,ios::binary);
 auto tmp=dest;tmp+=".partial";ofstream out(tmp,ios::binary);
 constexpr size_t M=8192;array<Datum,M> expected;array<int16_t,M> labels;
 for(size_t i=0;i<records.size();i+=M){
   auto count=min(M,records.size()-i);
   require(bool(compare.read((char*)expected.data(),count*32)),"read compare");
   for(size_t j=0;j<count;++j){
      require(!memcmp(&expected[j],&records[i+j].packed,32),"sample alignment");
      labels[j]=records[i+j].future;
   }
   out.write((char*)labels.data(),count*2);
 }
 out.close();require(bool(out),"label file");
 fs::rename(tmp,dest);
 double size=records.size();
 printf("%s games=%lld records=%zu changed=%lld absolute_probability_change=%.7f result_MSE_before=%.7f result_MSE_after=%.7f\n",stem.c_str(),games,records.size(),changed,mae/size,distr[0]/size,distr[1]/size);
 return 0;
}catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
