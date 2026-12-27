// Compare the cost of unconstrained and certified suffix/learned advisors.
// Input files contain prompts and previously published answers. Only feed accesses a new target.
#include "draft.hpp"
#include "edit_route.hpp"
using namespace std;
namespace routed {
using edit::Book;
using by::Sample;
struct Action{int step=0,s=0,free=0,forced=0,major=0,errors=0,shorts=0,peak=0;};
void fit(Book&b,const string&data,const string&fold,int ignore){
    ifstream in(data,ios::binary);
    ifstream group(fold);
    assert(in&&group);
    Sample r;int part,id;
    while(r.read(in)){
        if(!(group>>id>>part)||id!=int(r.id))throw runtime_error("order");
        if(part==ignore)continue;
        b.train(r.x.data()+r.p,r.r);
    }
}
const vector<string>modes={"suffix","bank","backoff","align","learn2","learn1","no_bank","broad"};
void evaluate(const Sample&r,const Book&b,ostream&f){
    int n=r.r;
    edit::Source x(r.x.data(),r.p);
    edit::Trace state(x,&b);
    vector<edit::Features>forecasts;
    vector<vector<int>>z(modes.size()+1,vector<int>(n));
    vector<int>can(n),distance(n);
    for(int i=0;i<n;++i){
        auto h=state.assess();
        z.back()[i]=h.strict;
        for(int m=0;m<int(modes.size());m++)z[m][i]=edit::head(x,h,m);
        int hi=5*state.e.lo;
        // A single conservative threshold shared by all simulations at this prefix.
        // credit(s) is true exactly while s is below this stored cutoff.
        int votes=0;
        auto& e=state.e;
        uint64_t upper=0,scale=e.power.back();
        for(auto c:e.d){
            int k=e.h-(c-e.lo);upper+=k>=0?e.power[k]:1;
        }
        while(scale<upper){scale=scale+(scale/5)*3+(scale%5)*3/5;votes++;}
        can[i]=hi-votes;
        assert(state.credit(max(0,can[i]))==false);
        if(can[i]>0)assert(state.credit(can[i]-1));
        state.feed(r.x[r.p+i],h);
        distance[i]=state.e.lo;
    }
    for(int m=0;m<int(modes.size());m++){
        int wrong=0;
        for(int i=0;i<n;i++)wrong+=z[m][i]!=r.x[r.p+i];
        f<<r.id<<','<<modes[m]<<','<<n<<','<<distance.back()<<','<<wrong;
        for(int w:{8,16,32}){
            for(int g:{0,1}){
                Action a;
                while(a.step<n){
                    int i=a.step;
                    bool paid=!g||can[i]>a.shorts;
                    auto&arr=paid?z[m]:z.back();
                    a.forced+=!paid;
                    int j=i;
                    while(j+1<n&&j<i+w&&arr[j]==r.x[r.p+j])j++;
                    ++a.s;a.step=j+1;
                    if(j<i+w&&a.step<n)a.shorts++;
                    if(g){
                        // For any intermediate prefix the strongest constraint is at the first new output:
                        // a shorter prefix cannot have greater minimum edit distance.
                        long long first=100ll*(i+1)+529ll*w*distance[i];
                        if(a.s>(first+100*w+99)/(100*(w+1)))throw logic_error("certified bound");
                        if(a.shorts*100>529*distance[j])throw logic_error("short round");
                    }
                }
                f<<','<<a.s;
                if(g)f<<','<<a.forced;
            }
        }
        f<<'\n';
    }
}
}
int main(int argc,char**argv){
    if(argc!=4)return 2;
    string root=argv[1],part=argv[2],name=argv[3];
    assert(part=="dev"||part=="held");
    const string leaf=root+"/"+name+"-"+part;
    ofstream out(leaf+"-route.csv");
    out<<"id,method,n,d,errors";
    for(int w:{8,16,32})out<<",c"<<w<<",g"<<w<<",f"<<w;
    out<<'\n';
    int total=0;
    for(int split=0;split<(part=="held"?1:2);split++){
        edit::Book b;
        for(string text:{"cie","hef"}){
            string path=root+"/"+text+"-dev";
            routed::fit(b,path+".bin",path+".groups",part=="held"?-1:split);
        }
        b.freeze();
        cerr<<"bank "<<b.texts<<" "<<b.steps<<" "<<b.table.size()<<" "<<double(clock())/CLOCKS_PER_SEC<<"\n";
        ifstream in(leaf+".bin",ios::binary);ifstream group(leaf+".groups");assert(in&&group&&out);
        by::Sample r;int fold,id;
        while(r.read(in)){
            if(!(group>>id>>fold)||int(r.id)!=id)throw runtime_error("bad fold");
            if(part=="dev"&&fold!=split)continue;
            routed::evaluate(r,b,out);
            if(++total%1000==0)cerr<<"tested "<<total<<" CPU "<<double(clock())/CLOCKS_PER_SEC<<"\n";
        }
    }
    cerr<<"complete "<<name<<" "<<part<<" "<<total<<" CPU "<<double(clock())/CLOCKS_PER_SEC<<"\n";
}
