import { Component, type ErrorInfo, type ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class AppErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'Unexpected rendering error.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Blackjack Lab UI error boundary caught:', error, info);
  }

  render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="mx-auto my-8 max-w-xl rounded-xl border border-mc-crimson/35 bg-mc-ivory p-6 text-mc-ink shadow-sm dark:border-[#F43F5E]/40 dark:bg-[#0D1A15] dark:text-mc-ivory"
        >
          <h2 className="font-display text-lg font-semibold text-mc-crimson dark:text-[#FDA4AF]">
            Blackjack Lab encountered an unexpected error
          </h2>
          <p className="mt-2 font-mono text-xs text-[#5F564B] dark:text-[#9CB0A6]">
            {this.state.message}
          </p>
          <button
            type="button"
            onClick={() => {
              this.setState({ hasError: false, message: '' });
              try {
                window.sessionStorage.removeItem('blackjack_lab_active_tab_v1');
              } catch {
                // ignore
              }
              window.location.reload();
            }}
            className="mt-4 min-h-[40px] rounded-lg bg-mc-pine px-4 py-2 text-xs font-semibold text-mc-ivory hover:bg-[#082E22] dark:bg-mc-pine-light dark:hover:bg-[#186E53]"
          >
            Reload Blackjack Lab
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
