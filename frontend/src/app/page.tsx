import { ApiStatus } from "@/components/api-status";

export default function Home() {
  return (
    <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col justify-center gap-8 px-6 py-24">
      <div>
        <h1 className="text-3xl font-semibold tracking-tight">MindVault AI</h1>
        <p className="mt-2 text-zinc-600 dark:text-zinc-400">
          Your AI second brain. Sign-in, documents and collections arrive in the next milestones.
        </p>
      </div>
      <section className="rounded-xl border border-zinc-200 p-5 dark:border-zinc-800">
        <h2 className="mb-3 text-sm font-medium uppercase tracking-wide text-zinc-500">
          Backend status
        </h2>
        <ApiStatus />
      </section>
    </main>
  );
}
