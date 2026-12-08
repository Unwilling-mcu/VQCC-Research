// SPDX-License-Identifier: Apache-2.0
// Global register allocation with condition-aware lifetimes. External register
// names and bit order are fixed; their physical labels may be recompacted.
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
using std::string;
using std::vector;

struct Frame {
    int epoch=-1;
    vector<int> atoms;
};
struct Allocation {
    std::ofstream& out;
    vector<int> slot, born, declared;
    vector<Frame> expr;
    vector<vector<int>> scoped{{}};
    std::set<int> free_slots;
    int high=0, labels=1, epoch=0;
    long long ended=0, alias_zeros=0, skipped=0, diag=0, moved_swaps=0;
    explicit Allocation(std::ofstream& stream):out(stream){}
    int depth()const{return int(scoped.size())-1;}
    void extend(int q) {
        if (q>16384) throw std::runtime_error("Unexpected quantum width");
        if (q>=int(slot.size())) {
            slot.resize(q+1,-1); born.resize(q+1,-1);
            declared.resize(q+1,-1); expr.resize(q+1);
        }
    }
    int reserve(int q) {
        if(slot[q]>=0) return slot[q];
        int p=high;
        if(free_slots.empty()) ++high;
        else {p=*free_slots.begin();free_slots.erase(free_slots.begin());}
        slot[q]=p;born[q]=depth();
        if(depth())scoped.back().push_back(q);
        expr[q]={epoch,{}};
        return p;
    }
    void release(int q) {
        if(slot[q]<0 || born[q]<depth())return;
        free_slots.insert(slot[q]);slot[q]=-1;born[q]=-1;++ended;
    }
    void opaque(int q) {expr[q]={epoch,{++labels}};}
    const vector<int>& value(int q) {
        if(expr[q].epoch!=epoch)opaque(q);
        return expr[q].atoms;
    }
    bool zero(int q)const {return slot[q]<0 || (expr[q].epoch==epoch && expr[q].atoms.empty());}
    void toggle(int target,const vector<int>& term) {
        auto& v=value(target);
        vector<int> merged;
        std::set_symmetric_difference(v.begin(),v.end(),term.begin(),term.end(),std::back_inserter(merged));
        if(merged.size()>12) opaque(target);
        else {
            expr[target].atoms=std::move(merged);
            if(expr[target].atoms.empty()) {++alias_zeros;release(target);}
        }
    }
    void line(const string& s) {
        size_t k=s.find(' '); string op=s.substr(0,k);
        if(op=="PUSH_CONDITION") {++epoch;scoped.emplace_back();out<<s<<"\n";return;}
        if(op=="POP_CONDITION") {
            if(!depth())throw std::runtime_error("Invalid condition scope");
            for(int q:scoped.back())if(born[q]==depth()) {
                --born[q];
                if(depth()>1)scoped[scoped.size()-2].push_back(q);
            }
            scoped.pop_back();++epoch;out<<s<<"\n";return;
        }
        size_t pos=s.find(" q");
        if(pos==string::npos){out<<s<<"\n";return;}
        int q[3], physical[3], count=0;
        size_t starts[3],ends[3];
        while(pos!=string::npos) {
            if(count==3)throw std::runtime_error("Unsupported quantum operands");
            starts[count]=pos+2;size_t end=starts[count];int bit=0;
            while(end<s.size()&&s[end]>='0'&&s[end]<='9')bit=10*bit+s[end++]-'0';
            if(end==starts[count])throw std::runtime_error("Unexpected quantum argument");
            ends[count]=end;q[count++]=bit;extend(bit);
            pos=s.find(" q",end);
        }
        if(op=="APPEND_TO_REGISTER") {
            if(declared[q[0]]<0) {declared[q[0]]=reserve(q[0]);opaque(q[0]);}
        } else if(op=="SWAP" && count==2 && depth()==0 && s.find(" if ")==string::npos) {
            // At the root we can rename where two logical values live.
            std::swap(slot[q[0]],slot[q[1]]);std::swap(born[q[0]],born[q[1]]);
            std::swap(expr[q[0]],expr[q[1]]);++moved_swaps;return;
        } else if(op=="CX" || op=="CCX" || op=="CSWAP" || op=="CZ" || op=="CCZ" || op=="Z") {
            int control_end=(op=="CZ"||op=="CCZ"||op=="Z")?count:(op=="CSWAP"?count-2:count-1);
            for(int i=0;i<control_end;i++)if(zero(q[i])) {
                ++skipped;
                if((op=="CCX"||op=="CCZ"||op=="CSWAP") && count==3)++diag;
                return;
            }
        }
        for(int i=0;i<count;i++)physical[i]=reserve(q[i]);
        size_t written=0;
        for(int i=0;i<count;i++) {
            out.write(s.data()+written,starts[i]-written);out<<physical[i];written=ends[i];
        }
        out.write(s.data()+written,s.size()-written);out<<'\n';
        bool guarded=s.find(" if ")!=string::npos;
        if(op=="HMR" || op=="R") {
            if(!guarded){expr[q[0]]={epoch,{}};release(q[0]);}else opaque(q[0]);
        } else if(op=="CX" && count==2 && !guarded)toggle(q[1],value(q[0]));
        else if(op=="X" && !guarded)toggle(q[0],{1});
        else if(op=="X"||op=="CCX"||op=="CX")opaque(q[count-1]);
        else if(op=="SWAP"||op=="CSWAP") {
            opaque(q[count-1]);opaque(q[count-2]);
        } else if(op!="Z"&&op!="CZ"&&op!="CCZ"&&op!="APPEND_TO_REGISTER")
            throw std::runtime_error("Unexpected quantum opcode: "+op);
    }
    void finish() {
        if(depth())throw std::runtime_error("Open condition");
        // Keep every surviving scratch value; restore the external register map.
        vector<int> destination(high,-1), used(high), current(high);
        for(int q=0;q<int(slot.size());q++)if(declared[q]>=0)used[declared[q]]=1;
        int count=std::accumulate(used.begin(),used.end(),0);
        for(int q=0;q<int(slot.size());q++)if(slot[q]>=0 && declared[q]<0)++count;
        if(count>high){high=count;destination.resize(high,-1);used.resize(high);current.resize(high);}
        for(int q=0;q<int(slot.size());q++)if(slot[q]>=0&&declared[q]>=0)destination[slot[q]]=declared[q];
        int j=0;
        for(int q=0;q<int(slot.size());q++)if(slot[q]>=0&&declared[q]<0){
            while(used[j])++j;
            destination[slot[q]]=j;used[j]=1;
        }
        std::fill(used.begin(),used.end(),0);
        for(int d:destination)if(d>=0)used[d]=1;
        j=0;
        for(int& d:destination)if(d<0){while(used[j])++j;d=j;used[j]=1;}
        for(int i=0;i<high;i++)while(destination[i]!=i){
            int other=destination[i];
            out<<"SWAP q"<<i<<" q"<<other<<"\n";std::swap(destination[i],destination[other]);
        }
    }
};

int main(int argc,char**argv){
    if(argc!=3)return 2;
    std::ifstream in(argv[1]);std::ofstream out(argv[2]);
    if(!in||!out)return 3;
    Allocation compiler(out);string line;
    while(std::getline(in,line))compiler.line(line);
    compiler.finish();out.flush();
    std::cout<<"{\"allocated\":"<<compiler.high<<",\"closed_lifetimes\":"<<compiler.ended
             <<",\"xor_frame_zeros\":"<<compiler.alias_zeros<<",\"zero_control_gates\":"<<compiler.skipped
             <<",\"zero_control_charged\":"<<compiler.diag<<",\"virtual_root_swaps\":"<<compiler.moved_swaps<<"}\n";
    return in.bad()||!out?4:0;
}
