// Predictive probability updates. At inference only the packed model and input are read.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using Id=uint64_t;
using Text=vector<uint8_t>;
using Probs=array<double,256>;
constexpr size_t MAX_CELLS=68600;
constexpr int N=64;
constexpr int K=7;
constexpr int MAX_WEIGHT=4095;
constexpr int KEY_SHIFT=21;
constexpr int OFF[K]={-1,1,-2,2,-3,3,-4};
struct Node {
    int repr=-1,total=0;
    vector<pair<int,int>> counts;
    void enter(int c,int i){
        repr=i;total++;
        for(auto &x:counts)if(x.first==c){x.second++;return;}
        counts.emplace_back(c,1);
    }
};
Text load(const string& path){
    ifstream f(path,ios::binary);
    if(!f)throw runtime_error("missing "+path);
    Text x(istreambuf_iterator<char>{f},{});
    assert(x.size() && x.size()%N==0);
    return x;
}
struct Candidate {
    Id cell=0;double gain=0;
    bool operator<(const Candidate& other)const{
        return gain!=other.gain?gain>other.gain:cell<other.cell;
    }
};
void update(Probs& p,Id atom){
    double alpha=double(atom&MAX_WEIGHT)/MAX_WEIGHT;
    for(double &v:p)v*=1-alpha;
    p[(atom>>12)&255]+=alpha;
}
struct Model {
    array<float,256> prior{};
    array<uint8_t,256> symbols{};
    vector<Id> table;
    Id key(const Text& data,int i,int k)const{
        Id h=1;
        for(int p=0;p<k;++p){
            int delta=OFF[p],j=i%N+delta;
            assert(delta!=0);
            int token=(j<0||j>=N)?63:int(symbols[data[i+delta]]);
            h=(h<<6)|token;
        }
        return h;
    }
    Probs predict(const Text& data,int i,int depth=K)const{
        Probs p;
        copy(begin(prior),end(prior),begin(p));
        for(int d=1;d<=depth;++d){
            Id k=key(data,i,d);
            for(auto z=lower_bound(table.begin(),table.end(),k<<KEY_SHIFT);z!=table.end()&&(*z>>KEY_SHIFT)==k;++z)update(p,*z);
        }
        return p;
    }
    Candidate best(const Node& node,const Probs& p,Id k,int step,double gamma)const{
        Candidate top;
        int n=node.total;
        if(n<2)return top;
        for(auto [c,q]:node.counts){
            if(q<2)continue;
            double prior=p[c];
            double plus=(q-1+gamma*prior)/(n-1+gamma);
            if(plus<=prior)continue;
            double minus=(q+gamma*prior)/(n-1+gamma);
            double gain=q*log(plus/prior);
            if(n>q)gain+=(n-q)*log((1-minus)/(1-prior));
            if(gain<=top.gain)continue;
            double alpha=(q-n*prior)/((n+gamma)*(1-prior));
            int w=clamp<int>(lround(alpha*MAX_WEIGHT),1,MAX_WEIGHT-1);
            Id z=(k<<KEY_SHIFT)|(Id(step)<<20)|(Id(c)<<12)|w;
            top={z,gain};
        }
        return top;
    }
    void fit(const Text& train,double gamma,int max_atoms){
        array<int,256> unigrams{},idx;
        for(auto c:train)unigrams[c]++;
        iota(idx.begin(),idx.end(),0);
        sort(idx.begin(),idx.end(),[&](int a,int b){return unigrams[a]!=unigrams[b]?unigrams[a]>unigrams[b]:a<b;});
        symbols.fill(62);
        for(int i=0;i<62;++i)symbols[idx[i]]=i;
        for(int c=0;c<256;++c)prior[c]=(unigrams[c]+.1)/(train.size()+25.6);
        vector<Candidate> all;
        // An unpruned provisional table at each depth is used for training deeper proposals.
        for(int d=1;d<=K;++d){
            unordered_map<Id,Node> nodes;
            nodes.reserve(min<size_t>(train.size(),200000));
            for(int i=0;i<int(train.size());++i)nodes[key(train,i,d)].enter(train[i],i);
            size_t old=all.size();
            for(auto& [k,node]:nodes){
                if(node.total<2)continue;
                auto p=predict(train,node.repr,d-1);
                for(int t=0;t<max_atoms;++t){
                    auto atom=best(node,p,k,t,gamma);
                    if(atom.gain<=0)break;
                    // A second correction should never displace its first correction.
                    if(t>0)atom.gain=min(atom.gain,all.back().gain*.99999);
                    all.push_back(atom);update(p,atom.cell);
                }
            }
            for(size_t j=old;j<all.size();++j)table.push_back(all[j].cell);
            sort(table.begin(),table.end());
            cerr<<"depth "<<d<<" contexts "<<nodes.size()<<" candidates "<<all.size()-old<<endl;
        }
        sort(all.begin(),all.end());
        table.clear();
        for(size_t j=0;j<min(MAX_CELLS,all.size());++j)table.push_back(all[j].cell);
        sort(table.begin(),table.end());
    }
    void write(string file)const{
        ofstream f(file,ios::binary);
        Id n=table.size();
        f.write(reinterpret_cast<const char*>(prior.data()),sizeof(prior));
        f.write(reinterpret_cast<const char*>(symbols.data()),sizeof(symbols));
        f.write(reinterpret_cast<const char*>(&n),sizeof(n));
        f.write(reinterpret_cast<const char*>(table.data()),n*sizeof(Id));
        if(!f)throw runtime_error("write error "+file);
        cout<<"bytes "<<f.tellp()<<" cells "<<table.size()<<endl;
    }
    void read(string file){
        ifstream f(file,ios::binary);
        if(!f)throw runtime_error("missing "+file);
        Id n=0;
        f.read(reinterpret_cast<char*>(prior.data()),sizeof(prior));
        f.read(reinterpret_cast<char*>(symbols.data()),sizeof(symbols));
        f.read(reinterpret_cast<char*>(&n),sizeof(n));
        if(!f||n>MAX_CELLS)throw runtime_error("invalid cell count");
        table.resize(n);
        f.read(reinterpret_cast<char*>(table.data()),n*sizeof(Id));
        if(!f)throw runtime_error("short file");
        assert(is_sorted(table.begin(),table.end()));
    }
    void test(const Text& test,string file)const{
        ofstream f(file,ios::binary);
        double loss=0;int hits=0;
        for(int i=0;i<int(test.size());++i){
            auto p=predict(test,i);
            assert(abs(accumulate(p.begin(),p.end(),0.)-1)<2e-6);
            int pick=max_element(p.begin(),p.end())-p.begin();
            bool hit=pick==test[i];double nll=-log(p[test[i]]);
            float vals[]={float(nll),float(hit)};
            f.write(reinterpret_cast<const char*>(vals),sizeof(vals));
            hits+=hit;loss+=nll;
        }
        if(!f)throw runtime_error("writing scores");
        cout<<"positions "<<test.size()<<" bpb "<<loss/log(2.)/test.size()<<" accuracy "<<double(hits)/test.size()<<endl;
    }
};
int main(int argc,char** argv){
    if(argc!=5 && argc!=6)return 2;
    Model m;
    cout<<setprecision(9);
    string mode=argv[1];
    if(mode=="fit"){
        int atoms=argc==6?stoi(argv[5]):1;
        assert(atoms==1 || atoms==2);
        double gamma=stod(argv[4]);assert(gamma>0);
        m.fit(load(argv[2]),gamma,atoms);
        m.write(argv[3]);
    }else if(mode=="test"){
        m.read(argv[2]);m.test(load(argv[3]),argv[4]);
    }else return 2;
}
