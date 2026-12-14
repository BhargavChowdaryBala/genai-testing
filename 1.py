num1 = int(input("Enter num1 : "))
num2=int(input("Enter num2 : "))
num3=int(input("enter num3 : "))
add=num1+num2+num3
sub=num1-num2-num3
mul=num1*num2*num3

print(f" addition is {add} \n substration is {sub} \n multiplications is {mul} ")


while True:
    c=input("Enter your choice : ")
    if c=='add':
        print(f"addition is :{add}")
    elif c=='sub':
        print(f"substraction is : {sub}")
    elif c=='mul':
        print(f"multiplication is ;{mul}")
    elif c=='series':
        for i in range(num1,num2+1):
            print(i)
    else:
        print("Exiting...")
        break