from lift import csv, ProcessPoolExecutor,evaluate

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool, open('repeat.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('method k band seed success min_height'.split())
        jobs=[('full',211,.047,960000,96)]+[(m,11,.047,960000,96) for m in ['random-722','random-723','random-724','uniform','event']]
        for rows in pool.map(evaluate,jobs):
            w.writerows(rows)
