// CUDA validation outside the trainer. Read only. Both the selected NNUE
// and the full optimizer state can be tested without resuming training.
#define main training_entry
#include "../train/wings.cpp"
#undef main
static void demand(bool ok,const char* msg){ if(!ok)throw runtime_error(msg); }
int main(int argc,char** argv)try{
 demand(argc==6||argc==7,"usage: qa NET HELDOUT DEST optimizer|export MIX");
 const fs::path fname=argv[1], rows=argv[2], dest=argv[3];
 demand(dest!=rows && dest!=fname && dest.parent_path()==fs::path("qa"),"write under qa only");
 const float mix=stof(argv[5]);
 for(int x=0;x<256;x++)for(int y=0;y<256;y++)
    demand(((x*y+255)>>9)==(x*y*127+32512)/65025,"pairwise arithmetic");
 ifstream in(fname,ios::binary);
 Header h={};in.read((char*)&h,sizeof h);
#if defined(NJ_ANGLES) && defined(NJ_XRAY)
 const char* magic="NJUE06";
#elif defined(NJ_ANGLES)
 const char* magic="NJUE04";
#elif defined(NJ_XRAY)
 const char* magic="NJUE05";
#elif defined(NJ_SWIFT)
 const char* magic="NJUE03";
#else
 const char* magic="NJUE02";
#endif
 demand(bool(in)&&!memcmp(h.id,magic,6)&&h.qa==255&&h.qb==160,"bad header");
 Shape s(h.hidden,h.buckets,h.heads);
 int H=s.H;
 vector<float> host(s.size);
 auto read=[&]<typename T>(){T x{};in.read((char*)&x,sizeof x);return x;};
 auto a=[&](){return read.operator()<int16_t>();};
 auto b=[&](){return read.operator()<int32_t>();};
 for(int i=0;i<s.M+H;i++)host[i]=a()/255.f;
 for(int k=0;k<s.OB;k++)for(int i=0;i<2*H;i++)host[s.M+H+k*(2*H+1)+i]=a()/160.f;
 vector<int32_t> encodedBias(s.OB);
 for(int k=0;k<s.OB;k++){
   encodedBias[k]=b();
   host[s.M+H+k*(2*H+1)+2*H]=float(encodedBias[k]/10404000.);
 }
 for(int i=s.base;i<s.z0;i++)host[i]=a()/255.f;
 for(int k=0;k<s.OB;k++)for(int i=0;i<H;i+=4)for(int j=0;j<16;j++)for(int r=0;r<4;r++)
   host[s.z0+(k*16+j)*H+i+r]=read.operator()<int8_t>()/512.f;
 for(int i=s.z1;i<s.z2;i++)host[i]=b()/(512.f*127);
 for(int i=s.z2;i<s.size;i++)host[i]=read.operator()<float>();
 demand(bool(in)&&in.peek()==EOF,"network size");
 if(string(argv[4])!="export"){
    ifstream ckpt(argv[4],ios::binary);
    uint64_t hdr[4]{};ckpt.read((char*)hdr,sizeof hdr);
    demand(bool(ckpt)&&hdr[1]==h.step&&hdr[3]==s.all&&hdr[0]==0x4e4a545241494e31ull,"checkpoint shape");
    ckpt.seekg(32+12ull*s.all);
    vector<float> current(s.size);
    ckpt.read((char*)current.data(),current.size()*sizeof(float));
    demand(bool(ckpt)&&ckpt.peek()==EOF,"checkpoint size");
    for(int i=0;i<s.size;i++){
      const bool bias=i>=s.M+H&&i<s.base&&(i-s.M-H)%(2*H+1)==2*H;
      const float scale=i<s.M+H?255.f:i<s.base?(bias?10404000.f:160.f):i<s.z0?255.f:i<s.z1?512.f:i<s.z2?65024.f:0.f;
      demand(isfinite(current[i]),"non-finite coefficient");
      // Compare the integer bits. Decoding a direct-bias word to float
      // and subtracting it from the original can exceed half a unit.
      if(bias){
         int k=(i-s.M-H)/(2*H+1);
         demand(llround(double(current[i])*10404000.)==encodedBias[k],"direct bias word differs");
      }else{
         demand(scale?lrintf(current[i]*scale)==lrintf(host[i]*scale):current[i]==host[i],"weight word differs");
      }
    }
    if(argc==7){
      const string block=argv[6];
      demand(block=="rounded-residual"||block=="rounded-bias","test-mode");
      if(block=="rounded-bias"){
        for(int k=0;k<s.OB;k++){
          int idx=s.M+H+k*(H*2+1)+2*H;
          current[idx]=host[idx];
        }
      }else{
        for(int i=s.z1;i<s.z2;i++)current[i]=host[i];
      }
    }
    host.swap(current);
 }
 constexpr int N=4096;
 vector<Sample> positions(N);
 ifstream f(rows,ios::binary);f.read((char*)positions.data(),32*N);demand(bool(f),"sample data");
 Device gpu(s.H,s.B,s.OB);
 auto x=Device::mem(32*N), wt=Device::mem(s.size*4), metrics=Device::mem(N*16);
 ck(cuMemcpyHtoD(x,positions.data(),32*N));ck(cuMemcpyHtoD(wt,host.data(),s.size*4));
 gpu.run(gpu.stats,N,x,wt,metrics,mix);
 vector<float> output(N*4);ck(cuMemcpyDtoH(output.data(),metrics,N*16));
 for(float v:output)demand(isfinite(v),"non-finite logit");
 ofstream out(dest,ios::binary);out.write((char*)positions.data(),N*32);out.write((char*)output.data(),N*16);out.close();
 demand(bool(out),"writing output");
 cout<<"Replayed "<<N<<" records at step "<<h.step<<" via "<<argv[4]<<" after checking 65536 activation products."<<endl;
 return 0;
}catch(const exception& ex){cerr<<ex.what()<<endl;return 1;}
