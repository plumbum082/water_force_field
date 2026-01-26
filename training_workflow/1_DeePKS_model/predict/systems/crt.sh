#!/bin/bash
#read -p "name:" name
#read -p "n:" n 
name="2"
n=2
for((i=1;i<=${n};i++));do
    python gen_type.py ${n} gamo_${name}/gamo${name}_${i} ${i}
    cat gamo_${name}/gamo${name}_${i}/type.raw >> tmp
done
name="3"
n=3
for((i=1;i<=${n};i++));do
    python gen_type.py ${n} gamo_${name}/gamo${name}_${i} ${i}
    cat gamo_${name}/gamo${name}_${i}/type.raw >> tmp
done
name="4"
n=4
for((i=1;i<=${n};i++));do
    python gen_type.py ${n} gamo_${name}/gamo${name}_${i} ${i}
    cat gamo_${name}/gamo${name}_${i}/type.raw >> tmp
done
name="5"
n=5
for((i=1;i<=${n};i++));do
    python gen_type.py ${n} gamo_${name}/gamo${name}_${i} ${i}
    cat gamo_${name}/gamo${name}_${i}/type.raw >> tmp
done
name="5b"
n=5
for((i=1;i<=${n};i++));do
    python gen_type.py ${n} gamo_${name}/gamo${name}_${i} ${i}
    cat gamo_${name}/gamo${name}_${i}/type.raw >> tmp
done
