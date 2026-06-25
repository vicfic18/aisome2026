Listen()

Listen for connections on a socket
Header files: <sys/types.h> <sys/socket.h>

Syntax: int listen(int sockfd, int backlog)

Parameters:
a. sockfd: file descriptor that referst to the socket
b. backlog: max length to which queue of the pending connectiosn will grow

Return Value:   Success 0
                Error   -1 and errno is set



Read()
Write()
Send()
Receive()
Sendto()
Receivefrom()
Select()
Setsockopt()
Fcntl()
getpeername()
gethostname()
gethostbyname()
gethostbyaddr()