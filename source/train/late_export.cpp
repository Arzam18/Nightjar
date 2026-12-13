// Quantize an arithmetic mean of actual floating-point model parameters.
// No optimizer step or live file mutation. Rebuild the final single export
// first and compare it byte for byte before accepting the averaged export.
#define main merge_signed_exports
#include "average.cpp"
#undef main
#include <sstream>
#include <type_traits>
using namespace std;
struct Layout{
 int H,OB,buckets,m,base,links,proj,bias,remainder,stop;
 Layout(const Header& h):H(h.h),OB(h.o),buckets(h.b){
  string name(h.magic,6);
  links=name=="NJUE02"?11520:name=="NJUE04"?39168:name=="NJUE05"?16128:name=="NJUE06"?43776:0;
  check(links&&OB==8&&buckets==16&&H>0&&H<=2048&&H%512==0,"network layout");
  m=H*768*buckets;base=m+H+OB*(H*2+1);
  proj=base+128*links;bias=proj+OB*H*16;remainder=bias+OB*16;stop=remainder+1088*OB;
 }
 template<class T>void append(Blob& v,T x){
  size_t i=v.size();v.resize(i+sizeof(T));memcpy(v.data()+i,&x,sizeof x);
 }
 Blob encode(const vector<float>& a){
  Blob out;out.reserve(2*stop);
  for(int i=0;i<m+H;i++)append(out,int16_t(lrintf(a[i]*255.f)));
  for(int n=0;n<OB;n++)for(int i=0;i<2*H;i++)append(out,int16_t(lrintf(a[m+H+n*(2*H+1)+i]*160.f)));
  for(int n=0;n<OB;n++)append(out,int32_t(llround(a[m+H+n*(2*H+1)+2*H]*255.*255.*160.)));
  for(int i=base;i<proj;i++)append(out,int16_t(lrintf(a[i]*255.f)));
  for(int n=0;n<OB;n++)for(int i=0;i<H;i+=4)for(int j=0;j<16;j++)for(int r=0;r<4;r++)
       append(out,int8_t(lrintf(a[proj+(16*n+j)*H+i+r]*512.f)));
  for(int i=bias;i<remainder;i++)append(out,int32_t(lrintf(a[i]*512.f*127.f)));
  for(int i=remainder;i<stop;i++)append(out,a[i]);
  return out;
 }
};
int main(int argc,char**argv)try{
 check(argc==4,"late_export END.NET DIRECTORY OUTPUT.NET");
 fs::path last=argv[1],folder=argv[2],dest=argv[3];check(!fs::exists(dest),"output exists");
 ifstream f(last,ios::binary);Header h{};f.read((char*)&h,sizeof h);check(bool(f),"header");
 Layout shape(h);vector<float> one(shape.stop);
 vector<double> total(shape.stop);
 U signature=0;
 for(int i=4;i>=0;i--){
  int step=h.step-30720*i;
  auto p=folder/("batch-"+to_string(step)+".f32");
  U saved=0,variant=0,rows=0;
  ifstream meta(p.string()+".txt");meta>>saved>>variant>>rows;
  if(!signature)signature=variant;
  check(bool(meta)&&variant==signature&&saved==U(step)&&rows==U(shape.stop+770*shape.H+1),"optimizer lineage");
  ifstream input(p,ios::binary);input.read((char*)one.data(),one.size()*4);
  check(bool(input)&&input.peek()==EOF,"shape or size");
  for(size_t j=0;j<one.size();j++){
   check(std::isfinite(one[j])&&std::abs(one[j])<128,"invalid coefficient");
   total[j]+=one[j];
  }
 }
 auto final=shape.encode(one);
 check(::identity(final)==h.check,"last raw export checksum does not match trainer");
 Blob expected(final.size());f.read((char*)expected.data(),expected.size());
 check(bool(f)&&f.peek()==EOF&&final==expected,"last model changed");
 for(size_t i=0;i<one.size();i++)one[i]=float(total[i]/5.);
 auto packed=shape.encode(one);h.check=::identity(packed);
 ofstream out(dest,ios::binary);out.write((char*)&h,sizeof h);out.write((char*)packed.data(),packed.size());out.close();
 check(bool(out),"file not written");
 cout<<"Last unquantized state reproduced final export exactly, averaged "<<one.size()<<" coefficients, export digest "<<h.check<<endl;
 return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
