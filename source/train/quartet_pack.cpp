// Lossless dictionary and bit-packed pages. Confirm every location after
// packaging. This utility takes no third-party files or engine data.
#define main generation_entry
#include "quartet.cpp"
#undef main
#include "quartet_packed.hpp"
#include <unordered_map>
struct Key{
 std::array<U8,64> bytes;
 bool operator==(const Key&)const=default;
};
struct KeyHash{
 size_t operator()(const Key& key)const{
   U64 h=0xea61e1433af485ddULL;
   for(int i=0;i<8;i++){U64 v;memcpy(&v,key.bytes.data()+8*i,8);h=(h+v)*0x8753a98e736aa583ULL;h=std::rotl(h,13);}
   return h^(h>>27);
 }
};
int main(int argc,char**argv)try{
 if(argc!=2)return 2;
 std::vector<U32> directory(32,0);int offset=32;
 for(int j=0;j<30;j++){
    Class c(j);restore(c);directory[j]=offset;offset+=c.size()/64;
 }
 std::vector<U8> image(4*offset,0);directory.resize(offset);
 std::unordered_map<Key,U32,KeyHash> slots;
 slots.reserve(1250000);size_t widths[9]={};
 for(int j=0;j<30;j++){
   auto& raw=tables[j];
   for(size_t i=0;i<raw.size();i+=64){
     Key block;memcpy(block.bytes.data(),&raw[i],64);
     auto [it,newKey]=slots.try_emplace(block,U32(image.size()));
     directory[directory[j]+i/64]=it->second;
     if(!newKey)continue;
     int k=0;U8 codes[64]{},values[64]{};
     for(int z=0;z<64;z++){
       auto v=block.bytes[z];int rank=0;
       while(rank<k&&values[rank]!=v)++rank;
       if(rank==k)values[k++]=v;
       codes[z]=U8(rank);
     }
     int w=std::bit_width(unsigned(k)-1);
     if(w>4)w=8;
     ++widths[w];image.push_back(U8(w));
     if(w==8){image.insert(image.end(),block.bytes.begin(),block.bytes.end());continue;}
     image.insert(image.end(),values,values+(1<<w));
     if(!w)continue;
     U32 word=0;int bits=0;
     for(U8 x:codes){
       word|=U32(x)<<bits;bits+=w;
       if(bits>=8){image.push_back(word&255);word>>=8;bits-=8;}
     }
     require(!bits,"unaligned data");
   }
 }
 directory[30]=U32(image.size());directory[31]=0x34544a4e;
 image.push_back(0);
 memcpy(image.data(),directory.data(),directory.size()*4);
 long long checked=0;
 for(int j=0;j<30;j++){
   for(int p=0;p<int(tables[j].size());p++)require(unpack(image.data(),{j,p})==tables[j][p],"different value");
   checked+=tables[j].size();
 }
 fs::path destination(argv[1]);require(!fs::exists(destination),"already exists");
 std::ofstream out(destination,std::ios::binary);out.write((const char*)image.data(),image.size());out.close();require(bool(out),"write");
 std::cout<<"Checked "<<checked<<" states, compressed to "<<image.size()<<" bytes across "<<slots.size()<<" unique tiles. Tile counts";
 for(int n:{0,1,2,3,4,8})std::cout<<" "<<widths[n];std::cout<<std::endl;
 return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<std::endl;return 1;}
