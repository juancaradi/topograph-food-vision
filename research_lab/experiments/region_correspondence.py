"""Spatial affinity and maximum spanning forest."""
def pair_metrics(a,b):
    m,n=a['mask'],b['mask']; inter=int((m&n).sum()); union=int((m|n).sum())
    return inter/union,inter/min(a['area'],b['area']),inter


def forest(n,edges,threshold=0):
    """Maximum spanning forest of eligible edges. Filtration parameter t=1-affinity.
    Isolated nodes and final components remain essential in the restricted graph.
    """
    parent=list(range(n)); events=[]
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for e in sorted(edges,key=lambda e:(-e['affinity'],e['i'],e['j'])):
        if e['affinity']<threshold:continue
        a,b=root(e['i']),root(e['j'])
        if a==b:continue
        parent[max(a,b)]=min(a,b);events.append(dict(i=e['i'],j=e['j'],death=1-e['affinity'],affinity=e['affinity']))
    groups={}
    for i in range(n):groups.setdefault(root(i),[]).append(i)
    return list(groups.values()),events

