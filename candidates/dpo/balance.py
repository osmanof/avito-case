"""Small integer lower-bound flow: enforce vertical floors/caps and negative-type caps."""
from collections import defaultdict,deque
import math


class Flow:
    def __init__(self):self.edges=defaultdict(list)
    def add(self,u,v,capacity):
        a=[v,capacity,None];b=[u,0,a];a[2]=b;self.edges[u].append(a);self.edges[v].append(b);return a
    def send(self,s,t):
        total=0
        while True:
            parent={s:None};queue=deque([s])
            while queue and t not in parent:
                u=queue.popleft()
                for e in self.edges[u]:
                    if e[1]>0 and e[0] not in parent:parent[e[0]]=(u,e);queue.append(e[0])
            if t not in parent:return total
            amount=10**9;v=t
            while v!=s:u,e=parent[v];amount=min(amount,e[1]);v=u
            v=t
            while v!=s:u,e=parent[v];e[1]-=amount;e[2][1]+=amount;v=u
            total+=amount


def balanced_select(records,max_pairs=10000,vertical_cap=.35,type_cap=.5,minimum=None):
    minimum={'Services':.2,'Realty':.2} if minimum is None else minimum
    if not 0<vertical_cap<=1 or not 0<type_cap<=1 or sum(minimum.values())>1:raise ValueError('Invalid balance constraints')
    cells=defaultdict(list)
    for r in records:cells[(r['vertical'],r['negative_type'])].append(r)
    for items in cells.values():items.sort(key=lambda r:(-int(r['natural_error']),-r['rejected_minus_chosen'],r['pair_id']))
    verticals=sorted({v for v,_ in cells});types=sorted({t for _,t in cells})
    # Necessary capacity bounds avoid thousands of infeasible flow solves.
    upper=min(max_pairs,len(records))
    for v,share in minimum.items():
        if share:upper=min(upper,math.floor(sum(r['vertical']==v for r in records)/share+1e-9))
    for field,values,cap in (('vertical',verticals,vertical_cap),('negative_type',types,type_cap)):
        if cap<1:
            for value in values:
                others=sum(r[field]!=value for r in records)
                upper=min(upper,math.floor(others/(1-cap)+1e-9))
    for n in range(upper,0,-1):
        graph=Flow();demand=defaultdict(int);handles={}
        def edge(u,v,lo,hi):
            if hi<lo:return None
            e=graph.add(u,v,hi-lo);demand[u]-=lo;demand[v]+=lo;return e
        possible=True
        for v in sorted(set(verticals)|set(minimum)):
            lo=math.ceil(minimum.get(v,0)*n);hi=min(sum(len(x) for (a,_),x in cells.items() if a==v),math.floor(vertical_cap*n))
            if hi<lo:possible=False;break
            edge('S','v:'+v,lo,hi)
        if not possible:continue
        # Put natural-error-rich cells first; within each selected cell use the hardest natural pairs first.
        for (v,t),items in sorted(cells.items(),key=lambda x:(-sum(r['natural_error'] for r in x[1]),x[0])):
            e=edge('v:'+v,'t:'+t,0,len(items));handles[(v,t)]=(e,len(items))
        for t in types:edge('t:'+t,'T',0,math.floor(type_cap*n))
        edge('T','S',n,n)
        needed=0
        for node,d in list(demand.items()):
            if d>0:graph.add('SS',node,d);needed+=d
            elif d<0:graph.add(node,'TT',-d)
        if graph.send('SS','TT')!=needed:continue
        selected=[]
        for cell,(e,capacity) in handles.items():selected.extend(cells[cell][:capacity-e[1]])
        assert len(selected)==n
        return sorted(selected,key=lambda r:(r['source_row_index'],r['pair_id']))
    return []
