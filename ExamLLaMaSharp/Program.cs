using LLama;
using LLama.Common;
using LLama.Examples;

public class ChatSessionWithRoleName
{
    public static async Task Main()
    {
        string modelPath = UserSettings.GetModelPath();

        var parameters = new ModelParams(modelPath)
        {
            ContextSize = 2048,              // 필요 컨텍스트에 맞춰 조정
            GpuLayerCount = 999,                // VRAM 한도 내에서 가능한 크게(모델/VRAM에 따라 상향)
            BatchSize = 1024,              // 프리필 배치 상향(n_batch)
            //UseFp16Memory = true,              // KV 캐시 FP16로 메모리 절감
            Threads = Math.Max(Environment.ProcessorCount / 2, 1),
            MainGpu = 0
        };
        using var model = LLamaWeights.LoadFromFile(parameters);
        using var context = model.CreateContext(parameters);
        var executor = new InteractiveExecutor(context);

        ChatSession session = new(executor);

 var inferenceParams = new InferenceParams
        {
            // 장문 방지
            MaxTokens  = 2048,
            // Stop 시퀀스 강화(환경에 맞게 추가/조정)
            AntiPrompts = new List<string> { "User:", "\nUser:", "</s>" },
     // 필요 시 샘플링 제어(버전 호환 고려하여 주석)
 };

        Console.ForegroundColor = ConsoleColor.Yellow;
        Console.WriteLine("The chat session has started.");

        // show the prompt
        Console.ForegroundColor = ConsoleColor.Green;
        string userInput = Console.ReadLine() ?? "";

        while (userInput != "exit")
        {
            await foreach (
                var text
                in session.ChatAsync(
                    new ChatHistory.Message(AuthorRole.User, userInput),
                    inferenceParams))
            {
                Console.ForegroundColor = ConsoleColor.White;
                Console.Write(text);
            }

            Console.ForegroundColor = ConsoleColor.Green;
            userInput = Console.ReadLine() ?? "";

            Console.ForegroundColor = ConsoleColor.White;
        }
    }
}