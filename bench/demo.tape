# Renders the local-AI demo to video with VHS (https://github.com/charmbracelet/vhs), off-screen.
#   brew install vhs && ./magic models   (wait for the models), then from magic-site:
#   vhs bench/demo.tape
# Timings in the video are real: the script waits for each step to finish.

Output media/local-ai-demo.mp4
Output media/local-ai-demo.gif

Set Shell zsh
Set FontSize 18
Set Width 1400
Set Height 860
Set Padding 28
Set Theme "Catppuccin Mocha"
Set TypingSpeed 45ms
Set WaitTimeout 240s
Set WaitPattern /press Enter/

Hide
Type "cd bench/.. && clear" Enter
Show

Type `./bench/demo.sh "What have I been learning about local AI models, and what should I do next?"`
Sleep 400ms
Enter
Wait
Sleep 3s

# 1. private
Enter
Wait
Sleep 4s

# 2. models
Enter
Wait
Sleep 5s

# 3. local RAG answer
Enter
Wait
Sleep 9s

# 4. streaming
Enter
Wait
Sleep 4s

# 5. benchmark
Enter
Wait+Screen /github.com/
Sleep 6s
