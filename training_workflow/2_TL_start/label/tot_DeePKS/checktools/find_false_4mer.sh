#!/bin/bash
i=0;
while read f;do
    echo $f
    false_number[$i]=$f
    let i+=1
done < <(awk '/False/{print NR}' 4mer.out)
echo i $i 
#echo ${false_number[*]}
j=0;
while read s;do
    echo $s
    start_number[$j]=$s
    let j+=1
done < <(awk '/start/{print NR}' 4mer.out)
echo j $j
#echo ${start_number[*]}
tetramer=$(grep -n "4mer" 4mer.out | awk -F: '{print $1}')
echo 4mer ${tetramer}
# gamo4_1=$(grep -n "gamo4_1" 4mer.out | awk -F: '{print $1}')
# echo gamo4_1 $gamo4_1
# gamo4_2=$(grep -n "gamo4_2" 4mer.out | awk -F: '{print $1}')
# echo gamo4_2 $gamo4_2
# gamo4_3=$(grep -n "gamo4_3" 4mer.out | awk -F: '{print $1}')
# echo gamo4_3 $gamo4_3
# gamo4_4=$(grep -n "gamo4_4" 4mer.out | awk -F: '{print $1}')
# echo gamo4_4 $gamo4_4
for elemf in ${false_number[*]};do
    if (($elemf < $tetramer));then
        echo $(($elemf-${start_number[0]})) >> false_4mer
    # elif (($elemf < $gamo4_1));then
    #     echo $(($elemf-${start_number[1]})) >> false_4mer
    # elif (($elemf < $gamo4_2));then
    #     echo $(($elemf-${start_number[2]})) >> false_4mer
    # elif (($elemf < $gamo4_3));then
    #     echo $(($elemf-${start_number[3]})) >> false_4mer
    # else
    #     echo $(($elemf-${start_number[4]})) >> false_4mer
    fi
done
python sort_undup.py false_4mer >> false_4mer_f
rm false_4mer
