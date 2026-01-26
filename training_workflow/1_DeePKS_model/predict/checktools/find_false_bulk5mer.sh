#!/bin/bash
i=0;
while read f;do
    echo $f
    false_number[$i]=$f
    let i+=1
done < <(awk '/False/{print NR}' bulk_5mer.out)
echo i $i 
#echo ${false_number[*]}
j=0;
while read s;do
    echo $s
    start_number[$j]=$s
    let j+=1
done < <(awk '/start/{print NR}' bulk_5mer.out)
echo j $j
#echo ${start_number[*]}
bulk_5mer=$(grep -n "bulk_5mer" bulk_5mer.out | awk -F: '{print $1}')
echo bulk_5mer ${bulk_5mer}
gamo5b_1=$(grep -n "gamo5b_1" bulk_5mer.out | awk -F: '{print $1}')
echo gamo5b_1 $gamo5b_1
gamo5b_2=$(grep -n "gamo5b_2" bulk_5mer.out | awk -F: '{print $1}')
echo gamo5b_2 $gamo5b_2
gamo5b_3=$(grep -n "gamo5b_3" bulk_5mer.out | awk -F: '{print $1}')
echo gamo5b_3 $gamo5b_3
gamo5b_4=$(grep -n "gamo5b_4" bulk_5mer.out | awk -F: '{print $1}')
echo gamo5b_4 $gamo5b_4
gamo5b_5=$(grep -n "gamo5b_5" bulk_5mer.out | awk -F: '{print $1}')
echo gamo5b_5 $gamo5b_5
for elemf in ${false_number[*]};do
    if (($elemf < $bulk_5mer));then
        echo $(($elemf-${start_number[0]})) >> false_bulk_5mer
    elif (($elemf < $gamo5b_1));then
        echo $(($elemf-${start_number[1]})) >> false_bulk_5mer
    elif (($elemf < $gamo5b_2));then
        echo $(($elemf-${start_number[2]})) >> false_bulk_5mer
    elif (($elemf < $gamo5b_3));then
        echo $(($elemf-${start_number[3]})) >> false_bulk_5mer
    elif (($elemf < $gamo5b_4));then
        echo $(($elemf-${start_number[4]})) >> false_bulk_5mer
    else
        echo $(($elemf-${start_number[5]})) >> false_bulk_5mer
    fi
done
python sort_undup.py false_bulk_5mer >> false_bulk_5mer_f
