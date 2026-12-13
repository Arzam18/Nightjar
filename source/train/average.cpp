// Average evenly spaced, already quantized exports from ONE training run.
// Input files in a single lineage retain their neuron identities. Never mix
// independent runs or the transformed in-memory permutations.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <string>
namespace fs=std::filesystem;
using U=std::uint64_t;
using Byte=std::uint8_t;
struct Header{char magic[8];int h,b,o,qa,qb,step;U check;};
static_assert(sizeof(Header)==40);
using Blob=std::vector<Byte>;
U identity(const Blob& v){
 U hash=14695981039346656037ull;
 for(auto b:v)hash=(hash^b)*1099511628211ull;
 return hash;
}
void check(bool test,const char* msg){if(!test)throw std::runtime_error(msg);}
template<class T>void combine(const std::vector<Blob>& source,Blob& out,size_t& offset,size_t n){
 check(offset+n*sizeof(T)<=out.size(),"truncated input");
 for(size_t i=0;i<n;i++){
    double sum=0.;
    for(const auto& row:source){
       T v;std::memcpy(&v,&row[offset],sizeof(T));
       check(std::isfinite(double(v)),"nonfinite coefficient");sum+=double(v);
    }
    double mean=sum/double(source.size());
    T value;
    if constexpr(std::is_floating_point_v<T>)value=T(mean);else value=T(std::nearbyint(mean));
    std::memcpy(&out[offset],&value,sizeof(T));offset+=sizeof(T);
 }
}
int main(int argc,char**argv)try{
 check(argc>=5&&argc<=19,"average OUT NET1 NET2 NET3 ...");
 const fs::path dest=argv[1],parent=fs::path(argv[2]).parent_path();
 check(!fs::exists(dest),"output exists");
 std::vector<Blob> parts;
 Header model{};
 for(int i=2;i<argc;++i){
  fs::path p(argv[i]);check(parent==p.parent_path(),"different source lineage");
  size_t length=fs::file_size(p);check(length>sizeof(Header),"size");
  std::ifstream f(p,std::ios::binary);
  Header h{};f.read((char*)&h,sizeof h);
  parts.emplace_back(length-sizeof h);auto& data=parts.back();
  f.read((char*)data.data(),data.size());
  check(bool(f)&&identity(data)==h.check,"source hash");
  if(i>2){
    check(!std::memcmp(&model,&h,offsetof(Header,step))&&h.step>model.step,"different architecture or unordered inputs");
    check(data.size()==parts[0].size(),"unequal shape");
  }
  model=h;std::cout<<p.filename()<<" step "<<h.step<<" id "<<h.check<<std::endl;
 }
 int features=0;std::string arch(model.magic,6);
 if(arch=="NJUE02")features=11520;
 if(arch=="NJUE03")features=2304;
 if(arch=="NJUE04")features=39168;
 if(arch=="NJUE05")features=16128;
 if(arch=="NJUE06")features=43776;
 check(features&&model.b==16&&model.o==8&&model.qa==255&&model.qb==160&&model.h%512==0&&model.h<=2048,"unknown format");
 Blob output(parts[0].size());size_t start=0;
 combine<std::int16_t>(parts,output,start,(model.b*768+1+model.o*2)*model.h);
 combine<std::int32_t>(parts,output,start,model.o);
 combine<std::int16_t>(parts,output,start,128*features);
 combine<std::int8_t>(parts,output,start,16*model.h*model.o);
 combine<std::int32_t>(parts,output,start,16*model.o);
 combine<float>(parts,output,start,(32*32+32+32)*model.o);
 check(start==output.size(),"leftover payload");model.check=identity(output);
 std::ofstream out(dest,std::ios::binary);
 out.write((const char*)&model,sizeof model);out.write((const char*)output.data(),output.size());out.close();
 check(bool(out),"output");
 std::cout<<"Averaged "<<parts.size()<<" checkpoints, id "<<model.check<<std::endl;
 return 0;
}catch(const std::exception& x){std::cerr<<x.what()<<std::endl;return 1;}
