// Backed-off character counts. The target byte never occurs in its own dictionary key.
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <fstream>
#include <algorithm>
#include <array>
#include <unordered_map>
#include <cassert>
using namespace std;
using Bytes=vector<uint8_t>;
using Row=array<float,256>;
using Matrix=vector<Row>;
struct Bucket {
 int n=0;
 vector<pair<int,int>> counts;
 void insert(int c){
  ++n;
  for(auto &p:counts) if(p.first==c){++p.second;return;}
  counts.emplace_back(c,1);
 }
};
int N=64;
Bytes tr,te;
Row prior{};
string prefix;
Bytes load(string name){
 ifstream f(name,ios::binary);
 if(!f) throw runtime_error("missing "+name);
 Bytes b(istreambuf_iterator<char>{f}, {});
 assert(!b.empty()&&b.size()%N==0);
 return b;
}
uint64_t key(const Bytes& data,int index,const vector<int>& order,int upto){
 int j=index%N;
 uint64_t k=0;
 for(int h=0;h<upto;++h){
  int delta=order[h];
  assert(delta!=0);
  int b=j+delta<0||j+delta>=N?256:int(data[index+delta]);
  k=(k<<9)|uint64_t(b);
 }
 return k;
}
void score(const Matrix& p,const string& name){
 double loss=0;int correct=0;
 ofstream out(prefix+"-"+name+".bin",ios::binary);
 for(int i=0;i<int(te.size());i++){
  const Row& u=p[i];
  int y=max_element(u.begin(),u.end())-u.begin();
  int hit=y==te[i];correct+=hit;
  float nll=-log(u[te[i]]);loss+=nll;
  if(!isfinite(nll))throw runtime_error("nonfinite");
  float row[2]={nll,float(hit)};
  out.write(reinterpret_cast<char*>(row),sizeof(row));
 }
 cout<<name<<","<<te.size()<<","<<double(correct)/te.size()<<","<<loss/log(2.)/te.size()<<endl;
}
Matrix chain(const vector<int>& order,const string& name,bool report){
 assert(order.size()<=7);
 Matrix pred(te.size(),prior);
 for(int k=1;k<=int(order.size());++k){
  unordered_map<uint64_t,Bucket> counts;
  counts.reserve(min(tr.size(),size_t(250000)));
  for(int j=0;j<int(tr.size());++j)counts[key(tr,j,order,k)].insert(tr[j]);
  for(int j=0;j<int(te.size());++j){
   auto it=counts.find(key(te,j,order,k));
   if(it==counts.end())continue;
   const Bucket& b=it->second;
   float gamma=float(b.counts.size())+.5f;
   float den=1.f/(gamma+b.n);
   Row& u=pred[j];
   for(float& prob:u)prob*=gamma*den;
   for(auto [c,n]:b.counts)u[c]+=float(n)*den;
  }
  if(report&&(k==2||k==4||k==6||k==7))score(pred,name+to_string(k));
 }
 return pred;
}
int main(int argc,char** argv){
 if(argc!=4)return 2;
 tr=load(argv[1]);te=load(argv[2]);prefix=argv[3];
 prior.fill(.1f);for(uint8_t c:tr)prior[c]+=1;
 for(float& p:prior)p/=float(tr.size()+25.6);
 cout<<"method,n,acc,bpb"<<endl;
 Matrix sym=chain({-1,1,-2,2,-3,3,-4},"symmetric",true);
 {
  Matrix inv=chain({1,-1,2,-2,3,-3,4},"inverse",false);
  for(size_t j=0;j<te.size();j++)for(int k=0;k<256;k++)sym[j][k]=.5f*(sym[j][k]+inv[j][k]);
  score(sym,"balanced");
 }
 Matrix left=chain({-1,-2,-3,-4,-5,-6,-7},"left",false);
 score(left,"left");
 {
  Matrix right=chain({1,2,3,4,5,6,7},"right",false);
  score(right,"right");
  for(size_t j=0;j<te.size();j++){
   Row& p=left[j];float den=0;
   for(int k=0;k<256;k++){
    p[k]*=right[j][k]/prior[k];den+=p[k];
   }
   for(float& v:p)v/=den;
  }
  score(left,"product");
 }
 for(size_t j=0;j<te.size();j++)for(int k=0;k<256;k++)sym[j][k]=.5f*(sym[j][k]+left[j][k]);
 score(sym,"mixture");
}
