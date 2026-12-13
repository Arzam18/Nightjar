// Nightjar NNUE training host. Windows, CUDA Driver API / NVRTC. No external
// learning framework. Use a new named directory for each experiment.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda.h>
#include <nvrtc.h>
#include <algorithm>
#include <array>
#include <string>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <sstream>
#include <random>
#include <cstdlib>
#include <vector>
#include <map>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <filesystem>
#include <thread>
#include <cstdint>
#include <numeric>
namespace fs=std::filesystem;
using namespace std;
using Time=chrono::steady_clock;
double seconds(Time::time_point a){return chrono::duration<double>(Time::now()-a).count();}
void ck(CUresult err){
 if(err==CUDA_SUCCESS)return;
 const char* desc="";cuGetErrorString(err,&desc);throw runtime_error(string("CUDA ")+to_string(int(err))+" "+desc);
}
void nv(nvrtcResult err){if(err!=NVRTC_SUCCESS)throw runtime_error(nvrtcGetErrorString(err));}
struct Device{
 CUdevice dev; CUcontext ctx;CUmodule module; CUfunction train,drive,stats,full;
 Device(int width,int kings,int outputs){
  ck(cuInit(0));ck(cuDeviceGet(&dev,0));
  char name[256];int major=0,minor=0;
  ck(cuDeviceGetName(name,255,dev));
  ck(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev));
  ck(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev));
  ck(cuDevicePrimaryCtxRetain(&ctx,dev));ck(cuCtxSetCurrent(ctx));
  ifstream file("train/flight.cu");if(!file)throw runtime_error("missing kernel source");
  ostringstream src;src<<"#define H "<<width<<"\n#define F 768\n#define B "<<kings<<"\n#define OB "<<outputs<<"\n"<<file.rdbuf();
  string source=src.str();
#ifdef NJ_HORIZON
  ifstream feature("train/pressure.cuh");if(!feature)throw runtime_error("missing relation source");
  ostringstream extra;extra<<"#define NJ_HORIZON 1\n";
#ifdef NJ_SWIFT
  extra<<"#define NJ_SWIFT 1\n";
#endif
#ifdef NJ_ANGLES
  extra<<"#define NJ_ANGLES 1\n";
#endif
#ifdef NJ_FOCUS
  extra<<"#define NJ_FOCUS 1\n";
#endif
#ifdef NJ_XRAY
  extra<<"#define NJ_XRAY 1\n";
#endif
#ifdef NJ_LUMEN
  extra<<"#define NJ_LUMEN 1\n";
#endif
  extra<<feature.rdbuf();
  source.replace(source.find("// NJ_INSERT"),12,extra.str());
#endif
  nvrtcProgram p;nv(nvrtcCreateProgram(&p,source.c_str(),"flight.cu",0,nullptr,nullptr));
  string arch="--gpu-architecture=sm_"+to_string(major)+to_string(minor);
  const char* options[]={arch.c_str(),"--std=c++17","--use_fast_math","--restrict"};
  auto result=nvrtcCompileProgram(p,4,options);
  size_t n=0;nv(nvrtcGetProgramLogSize(p,&n));
  if(n>1){vector<char> log(n);nv(nvrtcGetProgramLog(p,log.data()));cout<<log.data()<<endl;}
  nv(result);nv(nvrtcGetCUBINSize(p,&n));vector<char> data(n);
  nv(nvrtcGetCUBIN(p,data.data()));ck(cuModuleLoadData(&module,data.data()));nv(nvrtcDestroyProgram(&p));
  ck(cuModuleGetFunction(&train,module,"flight"));ck(cuModuleGetFunction(&drive,module,"update"));
  ck(cuModuleGetFunction(&stats,module,"measure"));ck(cuModuleGetFunction(&full,module,"exact"));
#if defined(NJ_HORIZON) && !defined(NJ_SWIFT)
  unsigned long long line[4096]={};unsigned short mask[4096]={};
  for(int a=0;a<64;a++)for(int b=0;b<64;b++){
    int i=a*64+b,dx=b%8-a%8,dy=b/8-a/8;
    if(a==b)continue;
    bool diag=abs(dx)==abs(dy),orth=!dx||!dy;
    if(diag||orth){
       int stride=(dx>0)-(dx<0)+8*((dy>0)-(dy<0));
       for(int q=a+stride;q!=b;q+=stride)line[i]|=1ull<<q;
    }
    for(int c=0;c<2;c++){
       int t=(abs(dx)==1&&dy==(c?-1:1))+(abs(dx*dy)==2)*2+diag*4+orth*8+(diag||orth)*16+(max(abs(dx),abs(dy))==1)*32;
       mask[i]|=t<<(c*6);
    }
  }
  CUdeviceptr ptr;size_t bytes;
  ck(cuModuleGetGlobal(&ptr,&bytes,module,"touch"));ck(cuMemcpyHtoD(ptr,mask,sizeof mask));
  ck(cuModuleGetGlobal(&ptr,&bytes,module,"between"));ck(cuMemcpyHtoD(ptr,line,sizeof line));
#endif
  cout<<"GPU "<<name<<" "<<arch<<endl;
 }
 ~Device(){cuModuleUnload(module);cuDevicePrimaryCtxRelease(dev);}
 static CUdeviceptr mem(size_t n){
   CUdeviceptr p;ck(cuMemAlloc(&p,n));ck(cuMemsetD8(p,0,n));return p;
 }
 template<typename...Args> void run(CUfunction kernel,int blocks,Args...values){
   void* params[]={static_cast<void*>(&values)...};
   ck(cuLaunchKernel(kernel,blocks,1,1,256,1,1,0,nullptr,params,nullptr));
 }
};
struct Shape{
 int H,B,OB,M,size,all,base,z0,z1,z2,z3,z4;
 static constexpr int RISK=128,L1=16,L2=32;
#ifdef NJ_SWIFT
 static constexpr int COUNT=2304;
#elif defined(NJ_ANGLES) && defined(NJ_XRAY)
 static constexpr int COUNT=43776;
#elif defined(NJ_ANGLES)
 static constexpr int COUNT=39168;
#elif defined(NJ_XRAY)
 static constexpr int COUNT=16128;
#else
 static constexpr int COUNT=11520;
#endif
 Shape(int width,int houses,int outputs):H(width),B(houses),OB(outputs){
  if(H%256||H<256||H>2048||B<1||B>16||OB!=8)throw runtime_error("shape");
  M=H*768*B;size=base=M+H+(2*H+1)*OB;
#ifdef NJ_HORIZON
  if(H%512)throw runtime_error("Pairwise activation needs multiples of 512");
  z0=base+RISK*COUNT;z1=z0+OB*H*L1;z2=z1+OB*L1;z3=z2+OB*L2*L2;z4=z3+OB*L2;size=z4+OB*L2;
#endif
  all=size+768*H+2*H+1;
 }
};
uint64_t digest(const void* blob,size_t len){
 uint64_t h=14695981039346656037ull;
 auto s=(const uint8_t*)blob;
 for(size_t i=0;i<len;++i)h=(h^s[i])*1099511628211ull;
 return h;
}
struct Header{
 char id[8];int32_t hidden,buckets,heads,qa,qb,step;uint64_t check;
};
static_assert(sizeof(Header)==40);
struct Sample{uint64_t occ,pcs[2];int16_t target;unsigned char result,wk,bk,n,ply,rule;};
static_assert(sizeof(Sample)==32);
struct Shard{string file;uint64_t rows;};
void syncFile(const fs::path& p){
 HANDLE f=CreateFileW(p.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,OPEN_EXISTING,0,nullptr);
 if(f==INVALID_HANDLE_VALUE)throw runtime_error("file flush open");
 BOOL ok=FlushFileBuffers(f);CloseHandle(f);if(!ok)throw runtime_error("data flush");
}
void install(const fs::path& p,const fs::path& dest){
 HANDLE fp=CreateFileW(p.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,0,nullptr);
 if(fp==INVALID_HANDLE_VALUE)throw runtime_error("file flush: open");
 BOOL ok=FlushFileBuffers(fp);CloseHandle(fp);if(!ok)throw runtime_error("file flush");
 if(!MoveFileExW(p.c_str(),dest.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
  throw runtime_error("checkpoint replace failed");
}
struct Weights:Shape{
 CUdeviceptr actual,gradient,underlying,momentum,variance;
 vector<float> temp;
 Weights(Shape s,unsigned seed):Shape(s),temp(s.all,0){
   actual=Device::mem(size*4);gradient=Device::mem(size*4);
   underlying=Device::mem(all*4);momentum=Device::mem(all*4);variance=Device::mem(all*4);
   mt19937 rand(seed);
   auto fresh=[&](float a){return uniform_real_distribution<float>(-a,a)(rand);};
   for(int i=0;i<768*H;i++)temp[size+i]=fresh(.039f);
   for(int i=0;i<M;i++)temp[i]=fresh(.006f);
   for(int i=0;i<H;i++)temp[M+i]=.154f+fresh(.04f);
   for(int i=0;i<2*H;i++)temp[size+768*H+i]=fresh(.044f);
#ifdef NJ_HORIZON
   for(int i=base;i<z0;i++)temp[i]=fresh(.0125f);
   for(int i=z0;i<z1;i++)temp[i]=fresh(.064f);
   for(int i=z1;i<z2;i++)temp[i]=.185f+fresh(.044f);
   for(int i=z2;i<z3;i++)temp[i]=fresh(.204f);
   for(int i=z3;i<z4;i++)temp[i]=.284f+fresh(.074f);
   for(int i=z4;i<size;i++)temp[i]=fresh(.093f);
#endif
   ck(cuMemcpyHtoD(underlying,temp.data(),all*4));
   for(int i=0;i<M;i++)temp[i]+=temp[size+i%(768*H)];
   for(int i=M+H;i<base;i++)temp[i]+=temp[size+768*H+(i-M-H)%(2*H+1)];
#ifdef NJ_HORIZON
   for(int i=z0;i<z1;i++)temp[i]=nearbyintf(temp[i]*512.f)/512.f;
#endif
   ck(cuMemcpyHtoD(actual,temp.data(),size*4));
 }
#ifdef NJ_EXTEND
 // An exact expansion of an earlier Nightjar 02 checkpoint. The old contact
 // response is repeated in four directions; king-screen weights begin at zero.
 // Adam moments restart from zero and the parent file stays read-only.
 uint64_t extend(const fs::path& path,uint64_t expected,uint64_t parentStep,bool initialize){
   if(Shape::COUNT!=43776)throw runtime_error("extended layers missing");
   const int oldZ=base+11520*128;
   const int oldSize=size-(43776-11520)*128,oldAll=oldSize+770*H+1;
   uint64_t hdr[4]{};ifstream file(path,ios::binary);
   file.read((char*)hdr,sizeof hdr);
   if(!file||hdr[0]!=0x4e4a545241494e31ull||hdr[1]!=parentStep||hdr[2]!=expected||hdr[3]!=uint64_t(oldAll)||
      fs::file_size(path)!=32+4ull*(oldAll*3+oldSize))throw runtime_error("incompatible parent or data order");
   uint64_t fingerprint=0;
   for(int phase=0;phase<2;phase++){
      const int previous=phase?oldSize:oldAll;
      vector<float> source(previous);
      file.seekg(32ull+(phase?12ull*oldAll:0ull));
      file.read((char*)source.data(),4ull*previous);
      if(!file)throw runtime_error("short parent checkpoint");
      fingerprint=fingerprint*16777619+digest(source.data(),4ull*previous);
      if(!initialize)continue;
      fill(temp.begin(),temp.end(),0.f);
      copy_n(source.begin(),base,temp.begin());
      for(int k=0;k<4;++k)copy_n(source.begin()+base,9216*128,temp.begin()+base+9216*128*k);
      copy_n(source.begin()+base+9216*128,2304*128,temp.begin()+base+36864*128);
      copy(source.begin()+oldZ,source.end(),temp.begin()+z0);
      ck(cuMemcpyHtoD(phase?actual:underlying,temp.data(),(phase?size:all)*4ull));
   }
   cout<<"Expanded existing Nightjar checkpoint at batch "<<parentStep<<" into 4 direction bins and a neutral king-screen block."<<endl;
   return fingerprint;
 }
#endif
 void exportNet(const fs::path& dest,int step){
   ck(cuMemcpyDtoH(temp.data(),actual,size*4));
   vector<int16_t> q;q.reserve(size+OB);
   auto add=[&](float f,float scale){
     if(!isfinite(f)||abs(f)>128)throw runtime_error("numerical instability");
     q.push_back(int16_t(lrintf(f*scale)));
   };
   for(int i=0;i<M+H;++i)add(temp[i],255.f);
   for(int k=0;k<OB;k++)for(int i=0;i<2*H;i++)add(temp[M+H+k*(2*H+1)+i],160.f);
   for(int k=0;k<OB;k++){
    int32_t v=int32_t(llround(temp[M+H+k*(2*H+1)+2*H]*255.*255.*160.));q.push_back(v&65535);q.push_back(v>>16);
   }
#ifdef NJ_HORIZON
   for(int i=base;i<z0;i++)add(temp[i],255.f);
   // CPU dot product layout: 4 activations x 16 outputs per cache line.
   for(int h=0;h<OB;h++)for(int a=0;a<H;a+=4)for(int j=0;j<L1;j++)for(int l=0;l<4;l+=2){
     int index=z0+(h*L1+j)*H+a+l;
     int8_t p=int8_t(lrintf(temp[index]*512.f)),r=int8_t(lrintf(temp[index+1]*512.f));
     q.push_back(int16_t(uint8_t(p)|(uint16_t(uint8_t(r))<<8)));
   }
   for(int i=z1;i<size;i++){
     int32_t v=0;
     if(i<z2)v=int32_t(lrintf(temp[i]*512*127));
     else memcpy(&v,temp.data()+i,4);
     q.push_back(v&65535);q.push_back(v>>16);
   }
#ifdef NJ_SWIFT
   Header h={"NJUE03",H,B,OB,255,160,step,digest(q.data(),q.size()*2)};
#elif defined(NJ_ANGLES) && defined(NJ_XRAY)
   Header h={"NJUE06",H,B,OB,255,160,step,digest(q.data(),q.size()*2)};
#elif defined(NJ_ANGLES)
   Header h={"NJUE04",H,B,OB,255,160,step,digest(q.data(),q.size()*2)};
#elif defined(NJ_XRAY)
   Header h={"NJUE05",H,B,OB,255,160,step,digest(q.data(),q.size()*2)};
#else
   Header h={"NJUE02",H,B,OB,255,160,step,digest(q.data(),q.size()*2)};
#endif
#else
   Header h={"NJUE01",H,B,OB,255,160,step,digest(q.data(),q.size()*2)};
#endif
   string tmp=dest.string()+".tmp";ofstream out(tmp,ios::binary);
   out.write((const char*)&h,sizeof h);out.write((const char*)q.data(),q.size()*2);out.close();
   if(!out)throw runtime_error("writing model failed");install(tmp,dest);
 }
 void snapshot(const fs::path& dest,int step,bool write,uint64_t id){
   uint64_t h[]={0x4e4a545241494e31ull,(uint64_t)step,id,(uint64_t)all};
   if(write){
     string tmp=dest.string()+".tmp";ofstream out(tmp,ios::binary);out.write((const char*)h,sizeof h);
     for(auto a:{underlying,momentum,variance,actual}){
       size_t n=(a==actual?size:all)*4;ck(cuMemcpyDtoH(temp.data(),a,n));
       out.write((const char*)temp.data(),n);
     }
     out.close();if(!out)throw runtime_error("checkpoint interrupted");
     auto prev=dest.parent_path()/"previous.bin";
     if(fs::exists(dest)&&!MoveFileExW(dest.c_str(),prev.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))throw runtime_error("preserve prior checkpoint");
     install(tmp,dest);
   }else{
     ifstream in(dest,ios::binary);uint64_t hdr[4];in.read((char*)hdr,sizeof hdr);
     if(!in||hdr[0]!=h[0]||hdr[2]!=id||hdr[3]!=all)throw runtime_error("checkpoint signature or dataset mismatch");
     for(auto a:{underlying,momentum,variance,actual}){
       size_t n=(a==actual?size:all)*4;in.read((char*)temp.data(),n);
       if(!in)throw runtime_error("incomplete checkpoint");
       ck(cuMemcpyHtoD(a,temp.data(),n));
     }
   }
 }
};
struct Block{size_t file;uint64_t offset;};
struct Dataset{
 int batch;
 vector<Shard> shards;vector<Block> blocks;vector<float> val;
 vector<Sample> hold;
 string signature;
 void add(string name,bool validation){
   ifstream f(name,ios::binary|ios::ate);
   if(!f||f.tellg()<32)throw runtime_error("missing data: "+name);
   uint64_t n=f.tellg()/32;
   signature+=name+":"+to_string(n)+";";
   if(validation){
     size_t total=min(4ull*batch,n);
     size_t old=hold.size();hold.resize(old+total);
     f.seekg(0);f.read((char*)(hold.data()+old),total*32);return;
   }
   for(uint64_t j=0;j+batch*4<=n;j+=batch*4)blocks.push_back({shards.size(),j});
   shards.push_back({name,n});
 }
 Dataset(const string &manifest,int stepSize):batch(stepSize){
    ifstream file(manifest);string op,path;
    while(file>>op>>path)add(path,op=="valid");
    if(hold.empty()||blocks.empty())throw runtime_error("invalid data list");
    cout<<shards.size()<<" training files, "<<blocks.size()*4ull*batch<<" samples per sweep, "<<hold.size()<<" held out\n";
 }
};

int main(int argc,char**argv)try{
 SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS);
 if(argc<7){cerr<<"wings outdir list hidden batches batchsize duty [buckets=16] [seed=1226] [lr=.0012] [mix=.21]\n";return 1;}
 fs::path out(argv[1]);string list=argv[2];int H=stoi(argv[3]),total=stoi(argv[4]),bs=stoi(argv[5]);
 double duty=clamp(stod(argv[6]),.03,1.0);
 int B=argc>7?stoi(argv[7]):16,seed=argc>8?stoi(argv[8]):1226;
 double maxLR=argc>9?stod(argv[9]):.0012;float mix=argc>10?stof(argv[10]):.21f;
 if(bs%256||total%4||total<4||bs<1024)throw runtime_error("batch size or step count");
 fs::create_directories(out);
 const int report=max(64,(min(2048,total/24)/4)*4);
 const int ckEvery=max(512,report*3);
#ifdef NJ_DISTANCE
 if(_setmaxstdio(2048)<1024)throw runtime_error("insufficient file descriptors");
#endif
 Shape shape(H,B,8);
 Device gpu(H,B,8);Weights weights(shape,seed);Dataset data(list,bs);
 uint64_t id=digest(data.signature.data(),data.signature.size())^(uint64_t(bs)<<32)^seed;
#ifdef NJ_HORIZON
 id^=0x484f52495a4f4e31ULL;
#ifdef NJ_SWIFT
 id^=0x53574946544e4a33ULL;
#endif
#endif
 int step=0;
#ifdef NJ_ANGLES
 id^=0x6e6a616e676c6573ULL;
#endif
#ifdef NJ_FOCUS
 id^=0x4e4a464f43555331ULL;
#endif
#ifdef NJ_DISTANCE
 id^=0x445354414e434531ULL;
#endif
#ifdef NJ_XRAY
 id^=0x50494e4b494e4731ULL;
#endif
#ifdef NJ_LUMEN
 id^=0x4c554d454e4c3231ULL;
#endif
 auto ckfile=out/"resume.bin";
 if(!fs::exists(ckfile)&&fs::exists(out/"previous.bin"))fs::copy_file(out/"previous.bin",ckfile);
 bool resume=fs::exists(ckfile);
#ifdef NJ_EXTEND
 if(argc!=14)throw runtime_error("parent checkpoint, original seed and source batch count required");
 uint64_t parentID=digest(data.signature.data(),data.signature.size())^(uint64_t(bs)<<32)^uint64_t(stoul(argv[12]))^0x484f52495a4f4e31ULL;
 id^=weights.extend(fs::path(argv[11]),parentID,stoull(argv[13]),!resume)^0x47524f574e303631ULL;
 if(!resume)weights.exportNet(out/"initial.nnue",0);
#endif
 if(resume){
   ifstream in(ckfile,ios::binary);uint64_t hdr[4];in.read((char*)hdr,sizeof hdr);step=(int)hdr[1];
   weights.snapshot(ckfile,step,false,id);
   if(step<1||step>total||step%4)throw runtime_error("Invalid resume step");
   cout<<"Resumed after "<<step<<" batches\n";
 }
 auto vals=Device::mem(data.hold.size()*32);
 auto metrics=Device::mem(data.hold.size()*4*4);
 ck(cuMemcpyHtoD(vals,data.hold.data(),data.hold.size()*32));
 vector<float> host(data.hold.size()*4);
 auto observe=[&](bool quant,int step){
   double raw=0,result=0,mse=0,mean=0,absz=0;
   size_t n=data.hold.size();
   for(size_t start=0;start<n;start+=bs)
    gpu.run(quant?gpu.stats:gpu.full,int(min<size_t>(bs,n-start)),vals+start*32,weights.actual,metrics+start*16,mix);
   ck(cuMemcpyDtoH(host.data(),metrics,n*16));
   for(size_t i=0;i<n;i++){
    raw+=host[i*4];result+=host[i*4+1];mse+=host[i*4+2];mean+=host[i*4+3];absz+=abs(host[i*4+3]);
   }
   if(!isfinite(mse))throw runtime_error("non-finite loss");
   ofstream log(out/"loss.csv",ios::app);
   log<<step<<','<<quant<<','<<setprecision(11)<<raw/n<<','<<result/n<<','<<mse/n<<','<<mean/n<<','<<absz/n<<"\n";
   cout<<" "<<(quant?"q":"f")<<"MSE="<<fixed<<setprecision(7)<<mse/n<<" eval="<<raw/n<<" result="<<result/n<<" abs="<<setprecision(4)<<absz/n;
   if(quant){
     ofstream check(out/"heldout.bin",ios::binary);
     check.write((char*)data.hold.data(),4096*32);check.write((char*)host.data(),4096*16);
   }
   return mse/n;
 };
 vector<size_t> order;
 int epoch=-1;
 vector<Sample> rows(size_t(bs)*4);
 auto batch=Device::mem(rows.size()*32);
 if(!resume){
    ofstream log(out/"loss.csv");log<<"step,quant,evaluation_mse,outcome_mse,mixed_mse,mean,mean_abs\n";
    log.close();
#ifdef NJ_EXTEND
    cout<<"transferred";
#else
    cout<<"untrained";
#endif
    observe(true,0);cout<<endl;
 }
 int startStep=step,prev=step;
 auto start=Time::now(),mark=start,throttle=mark,checkpoint=mark;
 vector<ifstream> inputs;
 for(const auto& s:data.shards)inputs.emplace_back(s.file,ios::binary);
#ifdef NJ_DISTANCE
 vector<ifstream> labels;vector<int16_t> scores(rows.size());
 for(const auto& s:data.shards){
   string stem=fs::path(s.file).stem().string();
   if(stem=="c96_00"||stem=="cb27_06"||stem=="d90_17")throw runtime_error("holdout contamination");
   auto aux=fs::path("data/future")/(stem+".f2");
   if(fs::file_size(aux)!=s.rows*2)throw runtime_error("labels and packed rows disagree");
   labels.emplace_back(aux,ios::binary);
   if(!labels.back())throw runtime_error("missing alternative training targets");
 }
#endif
 float lr=0;
 double best=1;{ifstream read(out/"best.txt");double val;if(read>>val)best=val;}
 float inv=1.f/bs;
 const int warm=min(total/8,800);
 const int warps=(768*H+H+H*2+1+shape.size-shape.base+255)/256;
 // A local competition can specify a hard Unix cutoff. With no value
 // supplied, reproduction on other days uses the ordinary batch limit.
 const char* cutoffText=std::getenv("NIGHTJAR_UNTIL");
 const auto cutoff=cutoffText?std::stoll(cutoffText):0;
 const auto timeUp=[&](){return cutoff && std::chrono::system_clock::to_time_t(std::chrono::system_clock::now())>=cutoff;};
 if(timeUp())throw runtime_error("development window already closed");
 while(step<total){
  const uint64_t group=step/4;
  if(int(group/data.blocks.size())!=epoch){
    epoch=int(group/data.blocks.size());
    order.resize(data.blocks.size());iota(order.begin(),order.end(),0);
    mt19937 rng(seed+epoch*653);shuffle(order.begin(),order.end(),rng);
  }
  Block bl=data.blocks[order[group%order.size()]];
  auto& in=inputs[bl.file];in.seekg(bl.offset*32);
  in.read((char*)rows.data(),rows.size()*32);
  if(!in)throw runtime_error("data I/O");
#ifdef NJ_DISTANCE
  // Replace scores only for a fit block, before its pseudo-random rotation.
  // The validation set stays in the original, independently held-out form.
  auto& f=labels[bl.file];f.seekg(bl.offset*2);
  f.read((char*)scores.data(),2*scores.size());
  if(!f)throw runtime_error("alternative score I/O");
  for(size_t k=0;k<rows.size();k++)rows[k].target=scores[k];
#endif
  const unsigned rotate=(epoch*313u+seed)%(4*bs);
  if(rotate)std::rotate(rows.begin(),rows.begin()+rotate,rows.end());
  ck(cuMemcpyHtoD(batch,rows.data(),rows.size()*32));
  for(int page=0;page<4;++page){
    ++step;
    double frac=double(step)/total;
    double mult=step<=warm?.086+.914*step/warm:.041+.959*(.5+.5*cos(3.14159265358979*clamp((frac-.065)/.935,0.,1.)));
    lr=(float)(maxLR*mult);
    float adapt=lr*float(sqrt(1-pow(.999,step))/(1-pow(.90,step)));
    float decay=1.f-lr*.013f;
    gpu.run(gpu.train,bs,batch+uint64_t(page)*bs*32,weights.actual,weights.gradient,mix);
    gpu.run(gpu.drive,warps,weights.actual,weights.gradient,weights.underlying,weights.momentum,weights.variance,adapt,inv,decay);
  }
  ck(cuCtxSynchronize());
  if(duty<.999){
    const double active=seconds(throttle);
    std::this_thread::sleep_for(chrono::microseconds((long long)(1e6*min(.45,active*(1/duty-1)))));
  }
  throttle=Time::now();
  bool stop=fs::exists(out/"STOP")||timeUp();
  bool end=step==total||stop;
  if(step%report==0||step==64||end||step==512||step==2048){
    cout<<"step "<<step<<"/"<<total<<" lr="<<setprecision(7)<<lr<<" sweep="<<epoch<<" "<<fixed<<setprecision(2)
        <<(step-prev)*double(bs)/seconds(mark)*1e-6<<" Mpos/s wall="<<seconds(start);
    double err=observe(true,step);
    if(step>=total-4||step==512||step==2048||step%(report*4)==0)observe(false,step);
    if(err<best){
      weights.exportNet(out/"best.nnue",step);best=err;
      ofstream(out/"best.tmp")<<setprecision(12)<<best<<" "<<step<<"\n";
     install(out/"best.tmp",out/"best.txt");
    }
    if(end||step==2048||step==512||step%(report*16)==0)weights.exportNet(out/("step-"+to_string(step)+".nnue"),step);
    cout<<endl;
    mark=Time::now();prev=step;
    ifstream gate(out/"duty.txt");double d;if(gate>>d)duty=clamp(d,.03,1.);
  }
  if(end||step%ckEvery==0||seconds(checkpoint)>140){
     syncFile(out/"loss.csv");syncFile(out/"heldout.bin");
     weights.snapshot(ckfile,step,true,id);checkpoint=Time::now();
     ofstream(out/"state.tmp")<<step<<" "<<total<<" "<<best<<" "<<duty<<endl;
     install(out/"state.tmp",out/"state.txt");
  }
  if(stop)break;
 }
 cout<<"Finished "<<step<<" steps. "<<(step-startStep)*uint64_t(bs)<<" training rows.\n";return 0;
}catch(const std::exception& e){cerr<<"Training error: "<<e.what()<<endl;return 1;}
