try:
    a=int(input("Enter a number: "))
    b=int(input("Enter another number: "))
    c=a/b
    print("The result of division is:", c)
except:
    print("Something went wrong. Please check your inputs.")
finally:
    print("I will always do my job.")