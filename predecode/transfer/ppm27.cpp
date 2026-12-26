// Static interpolated finite-order character LM. Input codes 1..26=a..z, 27=space.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Id=uint32_t;
using Text=vector<uint8_t>;
constexpr int V=27;
struct Row {
 Id suffix=0, edge[V]={}, counts[V]={};
 float value(int c) const {float p;memcpy(&p,counts+c,sizeof(p));return p;}
 void set(int c,float p){memcpy(counts+c,&p,sizeof(p));}
};
static_assert(sizeof(float)==4 && sizeof(Row)==220);
struct PPM {
 static constexpr Id B=16384;
 vector<unique_ptr<Row[]>> pages;
 size_t size=0,capacity;
 int K;
 bool truncated=false;
 PPM(int order,size_t cap):capacity(cap),K(order){allocate(0);}
 Row& at(Id i){return pages[i/B][i%B];}
 const Row& at(Id i) const{return pages[i/B][i%B];}
 Id allocate(Id suffix){
  if(size%B==0)pages.push_back(make_unique<Row[]>(B));
  Id id=size++;at(id).suffix=suffix;return id;
 }
 void fit(const Text& data){
  // prev[d] indexes the length-d suffix of the consumed stream.
  vector<Id> prev(K+1,0),after(K+1,0);
  int valid=0;
  for(unsigned c:data){
   int upto=0;
   for(int d=0;d<=valid;++d){
    Row& row=at(prev[d]);
    row.counts[c]++;
    if(d==K || d>upto)continue;
    Id& z=row.edge[c];
    if(!z){
     if(size<capacity)z=allocate(after[d]);else truncated=true;
    }
    if(z){after[d+1]=z;upto=d+1;}
   }
   valid=upto;swap(prev,after);
  }
  // Suffix states are always allocated before their longer contexts.
  for(Id i=0;i<size;++i){
   Row& r=at(i);
   assert(i==0 || r.suffix<i);
   uint64_t n=0,u=0;
   for(auto z:r.counts){n+=z;u+=(z!=0);}
   double escape=i?u+.5:2.7;
   const Row& parent=at(r.suffix);
   for(int c=0;c<V;++c){
    double p=i?parent.value(c):(1./V);
    if(!r.edge[c] && i)r.edge[c]=parent.edge[c];
    r.set(c,float((r.counts[c]+escape*p)/(double(n)+escape)));
   }
  }
  for(Id i=0;i<size;++i){
   Row& r=at(i);
   for(int c=0;c<V;++c)r.set(c,log(r.value(c)));
  }
 }
 double step(Id& state,int c) const{
  const Row& row=at(state);state=row.edge[c];return row.value(c);
 }
 double full(const Text& x)const{
  Id s=0;double lp=0;for(int c:x)lp+=step(s,c);return lp;
 }
 void scores(const Text& x,int pad,bool backward,bool check)const{
  int n=int(x.size())-2*pad;
  vector<Id> pre(x.size()+1);
  vector<double> lp(x.size()+1);
  Id s=0;
  for(size_t i=0;i<x.size();++i){
   double q=step(s,x[i]);
   lp[i+1]=lp[i]+q;pre[i+1]=s;
  }
  auto delta=[&](int i,int erase,int a=-1,int b=-1){
   i+=pad;
   int j=i+erase;Id state=pre[i];
   double val=lp[i]-lp[j];
   if(a>=0)val+=step(state,a);
   if(b>=0)val+=step(state,b);
   int limit=min<int>(x.size(),j+K);
   while(j<limit && state!=pre[j]){
    val+=step(state,x[j])-(lp[j+1]-lp[j]);++j;
   }
   if(check){
    Text other=x;
    other.erase(other.begin()+i,other.begin()+i+erase);
    if(b>=0)other.insert(other.begin()+i,b);
    if(a>=0)other.insert(other.begin()+i,a);
    double expected=full(other)-lp.back();
    if(abs(val-expected)>1e-7)throw runtime_error("local edit differs from full rescore");
   }
   return float(val);
  };
  vector<float> out((n+1)*28+n*28+max(0,n-1),0.f);
  float *ins=out.data(),*rep=ins+(n+1)*28,*swp=rep+n*28;
  for(int i=0;i<=n;++i){
   int ii=backward?n-i:i;
   for(int c=0;c<V;++c)ins[ii*28+c+1]=delta(i,0,c);
   if(i==n)break;
   int r=backward?n-1-i:i;
   rep[r*28]=delta(i,1);
   for(int c=0;c<V;++c)rep[r*28+c+1]=delta(i,1,c);
   if(i<n-1)swp[backward?n-2-i:i]=delta(i,2,x[i+1+pad],x[i+pad]);
  }
  cout.write(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(float));
 }
};
int main(int argc,char** argv){
 try{
  ios::sync_with_stdio(false);cin.tie(nullptr);
  size_t limit=0,cap=14000000;
  int order=6;
  bool back=false,pad=false,check=false,score_only=false;
  vector<string> names;
  for(int i=1;i<argc;++i){
   string a=argv[i];
   if(a=="--reverse")back=true;
   else if(a=="--pad")pad=true;
   else if(a=="--verify")check=true;
   else if(a=="--score-only")score_only=true;
   else if(a=="--limit"&&i+1<argc)limit=stoull(argv[++i]);
   else if(a=="--order"&&i+1<argc)order=stoi(argv[++i]);
   else if(a=="--max-states"&&i+1<argc)cap=stoull(argv[++i]);
   else if(a.substr(0,2)=="--")throw runtime_error("invalid argument "+a);
   else names.push_back(a);
  }
  if(names.empty()||order<0||order>32||cap<1||cap>15000000)
    throw runtime_error("usage: ppm27 [--reverse] [--order 6] [--pad] [--limit N] [--max-states K] [--verify] [--score-only] train.bin [news.bin]");
  Text data;array<char,65536> buf;
  for(const string& path:names){
   if(limit && data.size()>=limit)break;
   ifstream f(path,ios::binary);
   if(!f)throw runtime_error("cannot open "+path);
   while(f&&(!limit||data.size()<limit)){
    size_t take=limit?min(buf.size(),limit-data.size()):buf.size();
    f.read(buf.data(),take);
    for(int j=0;j<f.gcount();++j){
     auto z=static_cast<uint8_t>(buf[j]);
     if(z<1||z>V)throw runtime_error("training files require bytes 1..27");
     data.push_back(z-1);
    }
   }
  }
  if(data.empty())throw runtime_error("empty training data");
  if(back)reverse(data.begin(),data.end());
  PPM model(order,cap);model.fit(data);
  cerr<<"chars "<<data.size()<<" order "<<order<<" reversed "<<back
      <<" states "<<model.size<<" truncated "<<model.truncated
      <<" table_bytes "<<model.pages.size()*PPM::B*sizeof(Row)<<endl;
  Text().swap(data);
  string line;
  while(getline(cin,line)){
   if(!line.empty()&&line.back()=='\r')line.pop_back();
   Text x;
   if(pad)x.push_back(26);
   for(char c:line){
    if(c!=' '&&(c<'a'||c>'z'))throw runtime_error("stdin requires ASCII lowercase letters and spaces");
    x.push_back(c==' '?26:c-'a');
   }
   if(pad)x.push_back(26);
   if(back)reverse(x.begin(),x.end());
   if(score_only)cout<<setprecision(17)<<model.full(x)<<'\n';
   else model.scores(x,int(pad),back,check);
   cout.flush();
  }
  return 0;
 }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
